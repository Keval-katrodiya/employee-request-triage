"""MCP server with a single tool, search_policy, served over stdio."""

import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from triage_agent.retrieval import PolicyIndex, load_passages
from triage_agent.schemas import SearchResult

DEFAULT_POLICY_DIR = Path(__file__).resolve().parents[2] / "policies"

server = MCPServer("policy-search", log_level="WARNING")


@server.tool()
def search_policy(query: str) -> SearchResult:
    """Search the synthetic policy documents and return the most relevant passages."""
    folder = Path(os.environ.get("POLICY_DIR") or DEFAULT_POLICY_DIR)
    try:
        index = PolicyIndex(load_passages(folder))
    except (OSError, ValueError) as exc:
        raise ToolError(f"Policy documents could not be loaded: {exc}") from exc

    results = index.search(query)
    message = f"{len(results)} passage(s) found." if results else "No relevant policy found."
    return SearchResult(results=results, message=message)


if __name__ == "__main__":
    server.run()
