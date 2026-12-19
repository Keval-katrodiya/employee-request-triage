"""The triage workflow as a LangGraph graph.

classify -> extract -> check_requirements -> search_policy -> evaluate_evidence -> recommend
    |                          |
    +-------> clarify <--------+
"""

import asyncio
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from triage_agent import prompts
from triage_agent.policy_client import PolicySearchClient, PolicySearchError
from triage_agent.rules import (
    MISSING_PROMPTS,
    find_missing,
    is_specific,
    keep_grounded,
    question_as_topic,
    unsupported_numbers,
)
from triage_agent.schemas import (
    Action,
    Category,
    Classification,
    EvidenceAssessment,
    ExtractedInfo,
    PolicyMatch,
    TriageResult,
)

ACTIONS = {
    Category.NEW_REQUEST: Action.SUBMIT_NEW,
    Category.FOLLOW_UP: Action.FOLLOW_UP,
    Category.POLICY_GUIDANCE: Action.PROVIDE_GUIDANCE,
}

# The procedure that applies to a category whatever the concern is about.
PROCEDURE_QUERIES = {
    Category.NEW_REQUEST: "how to submit a new concern",
    Category.FOLLOW_UP: "follow up on existing case status update or additional information",
}


class LLMError(Exception):
    """The language model could not be reached or gave an unusable answer."""


class State(TypedDict, total=False):
    request: str
    category: Category
    extracted: ExtractedInfo
    missing: list[str]
    matches: list[PolicyMatch]
    procedure_policy: str | None
    error: str | None
    assessment: EvidenceAssessment | None
    result: TriageResult


def policy_queries(category: Category, info: ExtractedInfo) -> list[str]:
    queries = [PROCEDURE_QUERIES[category]] if category in PROCEDURE_QUERIES else []
    subject = info.policy_topic
    if category is Category.NEW_REQUEST and not is_specific(subject):
        subject = info.concern_description
    if subject and is_specific(subject):
        queries.append(subject)
    return queries


class TriageAgent:
    def __init__(
        self,
        model: Any,
        policy_client: PolicySearchClient | None = None,
        llm_timeout: float = 180,
    ):
        self._model = model
        self._llm_timeout = llm_timeout
        self._policies = policy_client or PolicySearchClient()
        self.graph = self._build()

    async def run(self, request: str) -> TriageResult:
        state = await self.graph.ainvoke({"request": request.strip()})
        return state["result"]

    def _build(self):
        graph = StateGraph(State)
        graph.add_node("classify", self._classify)
        graph.add_node("extract", self._extract)
        graph.add_node("check_requirements", self._check_requirements)
        graph.add_node("clarify", self._clarify)
        graph.add_node("search_policy", self._search_policy)
        graph.add_node("evaluate_evidence", self._evaluate_evidence)
        graph.add_node("recommend", self._recommend)

        graph.add_edge(START, "classify")
        graph.add_conditional_edges(
            "classify",
            lambda s: "clarify" if s["category"] is Category.UNCLEAR else "extract",
            ["clarify", "extract"],
        )
        graph.add_edge("extract", "check_requirements")
        graph.add_conditional_edges(
            "check_requirements",
            lambda s: "clarify" if s["missing"] else "search_policy",
            ["clarify", "search_policy"],
        )
        graph.add_edge("search_policy", "evaluate_evidence")
        graph.add_edge("evaluate_evidence", "recommend")
        graph.add_edge("clarify", END)
        graph.add_edge("recommend", END)
        return graph.compile()

    async def _ask(self, schema, system: str, content: str):
        """One LLM call that must return an instance of `schema`."""
        try:
            async with asyncio.timeout(self._llm_timeout):
                answer = await self._model.with_structured_output(schema).ainvoke(
                    [SystemMessage(system), HumanMessage(content)]
                )
        except TimeoutError as exc:
            raise LLMError(
                f"The language model did not finish within {self._llm_timeout:g} seconds."
            ) from exc
        except Exception as exc:
            raise LLMError(f"The language model call failed: {exc}") from exc
        if not isinstance(answer, schema):
            raise LLMError("The language model did not return the expected structure.")
        return answer

    async def _classify(self, state: State) -> State:
        if not state["request"]:
            return {"category": Category.UNCLEAR}
        answer = await self._ask(Classification, prompts.CLASSIFY, f"Request:\n{state['request']}")
        return {"category": answer.category}

    async def _extract(self, state: State) -> State:
        system = prompts.EXTRACT.format(
            category=state["category"].value, example=prompts.EXTRACT_EXAMPLES[state["category"]]
        )
        answer = await self._ask(ExtractedInfo, system, f"Request:\n{state['request']}")
        extracted = keep_grounded(state["request"], answer)
        if state["category"] is Category.POLICY_GUIDANCE:
            extracted = question_as_topic(state["request"], extracted)
        return {"extracted": extracted}

    def _check_requirements(self, state: State) -> State:
        return {"missing": find_missing(state["category"], state["extracted"])}

    def _clarify(self, state: State) -> State:
        info = state.get("extracted") or ExtractedInfo()
        missing = state.get("missing") or find_missing(state["category"], info)
        needed = " and ".join(MISSING_PROMPTS[item] for item in missing)
        if state["category"] is Category.UNCLEAR:
            guidance = (
                f"The request is unclear. Please say {needed}. "
                "If that is not possible, send the request for human review."
            )
        else:
            guidance = f"More information is needed before guidance can be given. Please provide {needed}."
        return {
            "result": TriageResult(
                category=state["category"],
                extracted_information=info,
                missing_information=missing,
                recommended_action=Action.REQUEST_INFORMATION,
                guidance=guidance,
                policy_references=[],
                policy_information_sufficient=None,
                policy_retrieval_error=None,
            )
        }

    async def _search_policy(self, state: State) -> State:
        matches: list[PolicyMatch] = []
        procedure_policy = None
        try:
            for query in policy_queries(state["category"], state["extracted"]):
                found = await self._policies.search(query)
                if found and query == PROCEDURE_QUERIES.get(state["category"]):
                    procedure_policy = found[0].policy_id
                matches += [m for m in found if m not in matches]
        except PolicySearchError as exc:
            return {"matches": [], "procedure_policy": None, "error": str(exc)}
        return {"matches": matches, "procedure_policy": procedure_policy, "error": None}

    async def _evaluate_evidence(self, state: State) -> State:
        """Ask the LLM to judge the evidence, then verify its answer."""
        matches = state["matches"]
        # "Submit" and "follow up" need a policy that describes how to do so.
        unsupported_action = state["category"] in PROCEDURE_QUERIES and not state["procedure_policy"]
        if not matches or unsupported_action:
            return {"assessment": None}
        passages = "\n\n".join(f"[{m.policy_id}] {m.policy_title}\n{m.excerpt}" for m in matches)
        system = prompts.ASSESS.format(
            category=state["category"].value,
            action=ACTIONS[state["category"]].value,
            test=prompts.EVIDENCE_TESTS[state["category"]],
            stance=prompts.STANCES[state["category"]],
        )
        answer = await self._ask(
            EvidenceAssessment,
            system,
            f"Request:\n{state['request']}\n\nPolicy passages:\n{passages}",
        )
        policy_ids = {m.policy_id for m in matches}
        invented = unsupported_numbers(answer.guidance, [state["request"], passages], policy_ids)
        cited = policy_ids & set(answer.cited_policy_ids)
        usable = answer.sufficient and answer.guidance.strip() and cited and not invented
        return {"assessment": answer if usable else None}

    def _recommend(self, state: State) -> State:
        assessment = state["assessment"]
        if assessment:
            action = ACTIONS[state["category"]]
            guidance = assessment.guidance.strip()
            # The policy that the action itself rests on is always listed.
            cited = {*assessment.cited_policy_ids, state["procedure_policy"]}
            references = [m for m in state["matches"] if m.policy_id in cited]
        else:
            action = Action.REQUEST_INFORMATION
            references = []
            if state["error"]:
                guidance = (
                    "The policy documents could not be searched, so no policy guidance is given. "
                    "Please try again later or send the request for human review."
                )
            else:
                guidance = (
                    "The available policy documents do not cover this request well enough to give "
                    "guidance. Please add detail if the topic was misread, or send the request "
                    "for human review."
                )
        return {
            "result": TriageResult(
                category=state["category"],
                extracted_information=state["extracted"],
                missing_information=[],
                recommended_action=action,
                guidance=guidance,
                policy_references=references,
                policy_information_sufficient=assessment is not None,
                policy_retrieval_error=state["error"],
            )
        }
