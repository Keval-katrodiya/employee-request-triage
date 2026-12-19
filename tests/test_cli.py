import asyncio
import json

import pytest
from langchain_core.runnables import RunnableLambda

from triage_agent import cli
from triage_agent.graph import LLMError, TriageAgent
from triage_agent.schemas import Category, ExtractedInfo


async def test_llm_failure_is_raised_as_a_clear_error(policy_client):
    class DownModel:
        def with_structured_output(self, schema, **_):
            def fail(_):
                raise ConnectionError("connection refused")

            return RunnableLambda(fail)

    with pytest.raises(LLMError, match="connection refused"):
        await TriageAgent(DownModel(), policy_client).run("What are the gift rules?")


async def test_reply_to_a_clarification_is_added_to_the_request(run_triage):
    incomplete = await run_triage(
        "I submitted a concern and want an update.", Category.FOLLOW_UP, ExtractedInfo()
    )
    seen = []

    class FakeAgent:
        async def run(self, request):
            seen.append(request)
            return incomplete

    await cli.converse(FakeAgent(), "I want an update.", ask=lambda _: "It is CBU-1042.", max_replies=1)
    assert seen == ["I want an update.", "I want an update.\nIt is CBU-1042."]


async def test_conversation_stops_when_the_user_has_nothing_to_add(run_triage):
    incomplete = await run_triage("Help", Category.UNCLEAR)
    calls = []

    class FakeAgent:
        async def run(self, request):
            calls.append(request)
            return incomplete

    await cli.converse(FakeAgent(), "Help", ask=lambda _: "", max_replies=3)
    assert calls == ["Help"]


async def test_output_is_valid_json_with_every_required_field(run_triage):
    result = await run_triage("Help", Category.UNCLEAR)
    assert set(json.loads(result.model_dump_json())) == {
        "category",
        "extracted_information",
        "missing_information",
        "recommended_action",
        "guidance",
        "policy_references",
        "policy_information_sufficient",
        "policy_retrieval_error",
        "disclaimer",
    }


async def test_llm_call_that_never_finishes_is_stopped(policy_client):
    class StuckModel:
        def with_structured_output(self, schema, **_):
            async def hang(_):
                await asyncio.sleep(60)

            return RunnableLambda(hang)

    agent = TriageAgent(StuckModel(), policy_client, llm_timeout=0.1)
    with pytest.raises(LLMError, match="did not finish within 0.1 seconds"):
        await agent.run("What are the gift rules?")


def test_llm_must_answer_every_extraction_field():
    schema = ExtractedInfo.model_json_schema()
    assert set(schema["required"]) == set(schema["properties"])


def test_default_model_has_an_output_limit(monkeypatch):
    monkeypatch.delenv("TRIAGE_MODEL", raising=False)
    assert cli.load_model().num_predict == cli.MAX_OUTPUT_TOKENS


@pytest.mark.parametrize("name", ["nonsense", "no-such-provider:model"])
def test_bad_model_setting_is_a_clear_error(monkeypatch, name):
    monkeypatch.setenv("TRIAGE_MODEL", name)
    with pytest.raises(LLMError, match="TRIAGE_MODEL"):
        cli.load_model()
