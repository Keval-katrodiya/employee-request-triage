"""Command line entry point."""

import argparse
import asyncio
import os
import sys

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

from triage_agent.graph import LLMError, TriageAgent
from triage_agent.schemas import TriageResult

DEFAULT_MODEL = "ollama:qwen2.5:3b"
# Enough for any of the structured answers. Stops a model that keeps on writing.
MAX_OUTPUT_TOKENS = 600


def load_model():
    """TRIAGE_MODEL has the form provider:model, for example openai:<model name>."""
    name = os.environ.get("TRIAGE_MODEL") or DEFAULT_MODEL
    limit = "num_predict" if name.startswith("ollama:") else "max_tokens"
    try:
        return init_chat_model(name, temperature=0, **{limit: MAX_OUTPUT_TOKENS})
    except Exception as exc:  # unknown provider, missing package or missing key
        reason = str(exc).splitlines()[0]
        raise LLMError(f"TRIAGE_MODEL={name} could not be loaded: {reason}") from exc


async def converse(agent, request: str, ask=input, max_replies: int = 2) -> TriageResult:
    """Run the agent and let the user fill in missing details a few times."""
    result = await agent.run(request)
    for _ in range(max_replies):
        if not result.missing_information:
            break
        reply = ask(f"\n{result.guidance}\n> ").strip()
        if not reply:
            break
        request = f"{request}\n{reply}"
        result = await agent.run(request)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(prog="triage", description="Triage an employee request.")
    parser.add_argument("request", help="the request text, in quotes")
    parser.add_argument(
        "-i", "--interactive", action="store_true", help="ask for missing information"
    )
    args = parser.parse_args()
    load_dotenv()
    sys.stdout.reconfigure(encoding="utf-8")

    async def run() -> TriageResult:
        agent = TriageAgent(load_model())
        return await converse(agent, args.request, max_replies=2 if args.interactive else 0)

    try:
        result = asyncio.run(run())
    except LLMError as exc:
        sys.exit(f"Error: {exc}")
    print(result.model_dump_json(indent=2))
