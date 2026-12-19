"""Shared fixtures.

Only the LLM is scripted in the default suite. The MCP server is the real one,
started as a subprocess, so the tests cover the actual protocol round trip.
"""

import sys
from pathlib import Path

import pytest
from langchain_core.runnables import RunnableLambda
from mcp import StdioServerParameters

from triage_agent.graph import TriageAgent
from triage_agent.policy_client import PolicySearchClient
from triage_agent.schemas import Classification, EvidenceAssessment, ExtractedInfo

ROOT = Path(__file__).resolve().parents[1]


class ScriptedModel:
    """Stands in for a chat model and returns a prepared answer per schema.

    Asking for a schema that was not scripted fails the test, which is how the
    tests prove that a step was skipped.
    """

    def __init__(self, *answers):
        self._answers = {type(answer): answer for answer in answers}
        self.prompts = {}

    def with_structured_output(self, schema, **_):
        def respond(messages):
            assert schema in self._answers, f"unexpected LLM call for {schema.__name__}"
            self.prompts[schema] = "\n".join(str(m.content) for m in messages)
            return self._answers[schema]

        return RunnableLambda(respond)


class SpyClient:
    """Wraps a PolicySearchClient and records the queries sent to it."""

    def __init__(self, inner):
        self.inner = inner
        self.queries = []

    async def search(self, query):
        self.queries.append(query)
        return await self.inner.search(query)


@pytest.fixture
def policy_client():
    return SpyClient(PolicySearchClient())


@pytest.fixture
def run_triage(policy_client):
    async def run(request, category, extracted=None, assessment=None, client=None):
        answers = [Classification(category=category, reason="scripted")]
        answers += [a for a in (extracted, assessment) if a is not None]
        model = ScriptedModel(*answers)
        agent = TriageAgent(model, client or policy_client)
        result = await agent.run(request)
        run.model = model
        return result

    return run


def python_server(code: str) -> StdioServerParameters:
    """An MCP server process running the given Python source."""
    return StdioServerParameters(command=sys.executable, args=["-c", code])


__all__ = ["Classification", "EvidenceAssessment", "ExtractedInfo"]
