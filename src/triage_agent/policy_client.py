"""Client side of the MCP connection."""

import asyncio
import os
import sys

from mcp import Client, StdioServerParameters

from triage_agent.schemas import PolicyMatch, SearchResult


class PolicySearchError(Exception):
    """search_policy could not be reached or did not return a usable result."""


def server_parameters(policy_dir: str | None = None) -> StdioServerParameters:
    """How to start the bundled server with the current Python interpreter."""
    policy_dir = policy_dir or os.environ.get("POLICY_DIR", "")
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "triage_agent.mcp_server"],
        env={"POLICY_DIR": policy_dir},
    )


class PolicySearchClient:
    def __init__(self, server: StdioServerParameters | None = None, timeout: float = 30):
        self._server = server or server_parameters()
        self._timeout = timeout

    async def search(self, query: str) -> list[PolicyMatch]:
        """Call search_policy. Every kind of failure becomes PolicySearchError."""
        try:
            async with asyncio.timeout(self._timeout):
                async with Client(self._server) as client:
                    result = await client.call_tool("search_policy", {"query": query})
            if result.is_error:
                detail = " ".join(getattr(block, "text", "") for block in result.content)
                raise PolicySearchError(f"search_policy returned an error: {detail.strip()}")
            return SearchResult.model_validate(result.structured_content).results
        except PolicySearchError:
            raise
        except TimeoutError as exc:
            raise PolicySearchError(
                f"The MCP server did not answer within {self._timeout:g} seconds."
            ) from exc
        except Exception as exc:
            raise PolicySearchError(
                f"The MCP policy search failed ({type(exc).__name__}): {exc}"
            ) from exc
