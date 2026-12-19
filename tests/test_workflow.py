"""The four scenarios required by the assignment, plus the rules around them."""

import pytest
from conftest import python_server
from mcp import StdioServerParameters

from triage_agent.policy_client import PolicySearchClient, server_parameters
from triage_agent.schemas import Action, Category, EvidenceAssessment, ExtractedInfo

FOLLOW_UP = (
    "I reported a possible conflict of interest two weeks ago, but I have not "
    "received an update. Should I submit a new request?"
)
FOLLOW_UP_INFO = ExtractedInfo(
    concern_description="possible conflict of interest", submission_period="two weeks ago"
)


# 1. Relevant policy retrieval


async def test_follow_up_is_answered_from_the_follow_up_policy(run_triage, policy_client):
    result = await run_triage(
        FOLLOW_UP,
        Category.FOLLOW_UP,
        FOLLOW_UP_INFO,
        EvidenceAssessment(
            sufficient=True,
            guidance="Follow up on the existing case and do not submit a new request.",
            cited_policy_ids=["POL-003"],
        ),
    )
    assert result.category is Category.FOLLOW_UP
    assert result.recommended_action is Action.FOLLOW_UP
    assert result.extracted_information.submission_period == "two weeks ago"
    assert result.missing_information == []
    assert result.policy_information_sufficient is True
    assert result.policy_retrieval_error is None
    assert {r.source_filename for r in result.policy_references} == {"existing_case_follow_up.md"}
    assert "advisory" in result.disclaimer.lower()
    assert len(policy_client.queries) == 1
    # The evidence shown to the LLM is what the MCP tool returned.
    assert "Duplicate submissions can delay the review" in run_triage.model.prompts[EvidenceAssessment]


async def test_policy_question_gets_policy_guidance(run_triage):
    result = await run_triage(
        "What guidance applies to possible conflicts of interest?",
        Category.POLICY_GUIDANCE,
        ExtractedInfo(policy_topic="possible conflicts of interest"),
        EvidenceAssessment(sufficient=True, guidance="Report it early.", cited_policy_ids=["POL-001"]),
    )
    assert result.recommended_action is Action.PROVIDE_GUIDANCE
    assert result.policy_references[0].policy_id == "POL-001"


async def test_complete_new_concern_is_sent_to_submission(run_triage):
    result = await run_triage(
        "Last week, I became aware of a possible conflict of interest involving a procurement decision.",
        Category.NEW_REQUEST,
        ExtractedInfo(
            concern_description="possible conflict of interest involving a procurement decision",
            incident_period="Last week",
        ),
        EvidenceAssessment(
            sufficient=True, guidance="Use the intake form.", cited_policy_ids=["POL-001", "POL-002"]
        ),
    )
    assert result.recommended_action is Action.SUBMIT_NEW
    assert {r.policy_id for r in result.policy_references} == {"POL-001", "POL-002"}


async def test_policy_behind_the_recommended_action_is_always_referenced(run_triage):
    # The LLM cites only the subject policy, but "submit a new request" rests on POL-002.
    result = await run_triage(
        "Last week, I became aware of a possible conflict of interest involving a procurement decision.",
        Category.NEW_REQUEST,
        ExtractedInfo(
            concern_description="possible conflict of interest involving a procurement decision",
            incident_period="Last week",
        ),
        EvidenceAssessment(sufficient=True, guidance="Report it early.", cited_policy_ids=["POL-001"]),
    )
    assert {r.policy_id for r in result.policy_references} == {"POL-001", "POL-002"}


async def test_question_itself_is_used_when_the_llm_misreads_the_topic(run_triage, policy_client):
    question = "Can I keep a gift card from a supplier?"
    result = await run_triage(
        question,
        Category.POLICY_GUIDANCE,
        ExtractedInfo(policy_topic="conflicts of interest"),
        EvidenceAssessment(sufficient=True, guidance="Decline gift cards.", cited_policy_ids=["POL-005"]),
    )
    assert policy_client.queries == [question]
    assert result.extracted_information.policy_topic == question
    assert result.recommended_action is Action.PROVIDE_GUIDANCE


# 2. Missing information


@pytest.mark.parametrize(
    ("request_text", "category", "extracted", "missing"),
    [
        (
            "I have a concern about a possible conflict of interest and want to know how to report it",
            Category.NEW_REQUEST,
            ExtractedInfo(concern_description="possible conflict of interest"),
            ["incident_period"],
        ),
        (
            "I submitted a concern and want an update.",
            Category.FOLLOW_UP,
            ExtractedInfo(),
            ["case_reference_or_submission_period"],
        ),
        ("What does the policy say?", Category.POLICY_GUIDANCE, ExtractedInfo(policy_topic="the policy"), ["policy_topic"]),
        ("Please explain the rules at work.", Category.POLICY_GUIDANCE, ExtractedInfo(), ["policy_topic"]),
    ],
)
async def test_missing_information_stops_before_the_search(
    run_triage, policy_client, request_text, category, extracted, missing
):
    result = await run_triage(request_text, category, extracted)
    assert result.category is category
    assert result.missing_information == missing
    assert result.recommended_action is Action.REQUEST_INFORMATION
    assert result.guidance
    assert result.policy_references == []
    assert policy_client.queries == []


async def test_invented_case_number_still_counts_as_missing(run_triage):
    result = await run_triage(
        "I submitted a concern and want an update.",
        Category.FOLLOW_UP,
        ExtractedInfo(case_reference="CBU-1042"),
    )
    assert result.extracted_information.case_reference is None
    assert result.missing_information == ["case_reference_or_submission_period"]


async def test_unclear_request_asks_for_clarification_without_searching(run_triage, policy_client):
    result = await run_triage("I need some help with a workplace matter.", Category.UNCLEAR)
    assert result.category is Category.UNCLEAR
    assert result.recommended_action is Action.REQUEST_INFORMATION
    assert result.missing_information == ["request_purpose"]
    assert "human review" in result.guidance
    assert policy_client.queries == []


async def test_blank_request_is_unclear_and_needs_no_llm(run_triage):
    result = await run_triage("   ", Category.POLICY_GUIDANCE)
    assert result.category is Category.UNCLEAR


# 3. Unsupported request


async def test_topic_outside_the_policies_is_reported_as_unsupported(run_triage, policy_client):
    # No EvidenceAssessment is scripted: the LLM must not be asked to write
    # guidance when the search found nothing.
    result = await run_triage(
        "How many days of parental leave do I get?",
        Category.POLICY_GUIDANCE,
        ExtractedInfo(policy_topic="parental leave"),
    )
    assert len(policy_client.queries) == 1
    assert result.policy_information_sufficient is False
    assert result.policy_references == []
    assert result.policy_retrieval_error is None
    assert result.recommended_action is Action.REQUEST_INFORMATION
    assert "do not cover" in result.guidance


async def test_retrieved_but_insufficient_evidence_gives_no_guidance(run_triage):
    result = await run_triage(
        "What is the penalty for a conflict of interest?",
        Category.POLICY_GUIDANCE,
        ExtractedInfo(policy_topic="penalty for a conflict of interest"),
        EvidenceAssessment(sufficient=False, guidance="Probably dismissal.", cited_policy_ids=["POL-001"]),
    )
    assert result.policy_information_sufficient is False
    assert "dismissal" not in result.guidance
    assert result.recommended_action is Action.REQUEST_INFORMATION


@pytest.mark.parametrize("cited", [[], ["POL-999"]])
async def test_guidance_without_a_real_citation_is_rejected(run_triage, cited):
    result = await run_triage(
        "What guidance applies to possible conflicts of interest?",
        Category.POLICY_GUIDANCE,
        ExtractedInfo(policy_topic="conflicts of interest"),
        EvidenceAssessment(sufficient=True, guidance="Made up.", cited_policy_ids=cited),
    )
    assert result.policy_information_sufficient is False
    assert "Made up" not in result.guidance


async def test_guidance_with_an_invented_deadline_is_rejected(run_triage):
    result = await run_triage(
        FOLLOW_UP,
        Category.FOLLOW_UP,
        FOLLOW_UP_INFO,
        EvidenceAssessment(
            sufficient=True, guidance="You will hear back within 30 days.", cited_policy_ids=["POL-003"]
        ),
    )
    assert result.policy_information_sufficient is False
    assert "30" not in result.guidance


async def test_uncited_policy_is_not_added_when_no_procedure_was_found(run_triage, policy_client):
    class SubjectOnly:
        async def search(self, query):
            return [] if query.startswith("how to submit") else await policy_client.search(query)

    result = await run_triage(
        "Last week my colleague had a conflict of interest and then faced retaliation.",
        Category.NEW_REQUEST,
        ExtractedInfo(concern_description="conflict of interest", incident_period="Last week"),
        EvidenceAssessment(sufficient=True, guidance="Report it.", cited_policy_ids=["POL-001"]),
        client=SubjectOnly(),
    )
    assert result.policy_information_sufficient is False


# 4. MCP failure


BROKEN_TOOL = """
from mcp.server.mcpserver import MCPServer
server = MCPServer("broken")
@server.tool()
def search_policy(query: str) -> dict:
    raise RuntimeError("index corrupted")
server.run()
"""

BAD_PAYLOAD = """
from mcp.server.mcpserver import MCPServer
server = MCPServer("bad")
@server.tool()
def search_policy(query: str) -> dict:
    return {"unexpected": True}
server.run()
"""


@pytest.mark.parametrize(
    ("server", "timeout", "expected_error"),
    [
        pytest.param(
            StdioServerParameters(command="no-such-command"), 30, "policy search failed", id="cannot-start"
        ),
        pytest.param(python_server("raise SystemExit(1)"), 30, "policy search failed", id="exits-at-once"),
        pytest.param(
            python_server("import time; time.sleep(60)"), 3, "did not answer within 3 seconds", id="never-answers"
        ),
        pytest.param(python_server(BROKEN_TOOL), 30, "returned an error", id="tool-raises"),
        pytest.param(python_server(BAD_PAYLOAD), 30, "ValidationError", id="malformed-result"),
        pytest.param(
            server_parameters("no/such/folder"), 30, "No policy documents found", id="policies-missing"
        ),
    ],
)
async def test_mcp_failure_is_reported_and_no_guidance_is_given(
    run_triage, server, timeout, expected_error
):
    client = PolicySearchClient(server, timeout=timeout)
    result = await run_triage(FOLLOW_UP, Category.FOLLOW_UP, FOLLOW_UP_INFO, client=client)
    assert result.category is Category.FOLLOW_UP
    assert expected_error in result.policy_retrieval_error
    assert result.policy_information_sufficient is False
    assert result.policy_references == []
    assert result.recommended_action is Action.REQUEST_INFORMATION
    assert "could not be searched" in result.guidance
