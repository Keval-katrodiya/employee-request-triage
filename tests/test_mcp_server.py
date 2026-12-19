from mcp import Client

from triage_agent.policy_client import PolicySearchClient, server_parameters


async def test_server_exposes_only_search_policy():
    async with Client(server_parameters()) as client:
        tools = (await client.list_tools()).tools
    assert [tool.name for tool in tools] == ["search_policy"]


async def test_search_returns_structured_matches_over_mcp():
    matches = await PolicySearchClient().search("conflict of interest")
    assert matches[0].policy_id == "POL-001"
    assert matches[0].policy_title == "Conflict of Interest Policy"
    assert matches[0].source_filename == "conflict_of_interest.md"
    assert matches[0].excerpt


async def test_no_match_is_an_empty_result_and_not_an_error():
    async with Client(server_parameters()) as client:
        result = await client.call_tool("search_policy", {"query": "parental leave"})
    assert not result.is_error
    assert result.structured_content == {"results": [], "message": "No relevant policy found."}
