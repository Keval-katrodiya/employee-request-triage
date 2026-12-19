from pathlib import Path

import pytest

from triage_agent.retrieval import PolicyIndex, load_passages

POLICIES = Path(__file__).resolve().parents[1] / "policies"


@pytest.fixture(scope="module")
def index():
    return PolicyIndex(load_passages(POLICIES))


@pytest.mark.parametrize(
    ("query", "policy_id"),
    [
        ("possible conflicts of interest", "POL-001"),
        ("how to submit a new concern", "POL-002"),
        ("follow up on existing case, no update received", "POL-003"),
        ("protection from retaliation", "POL-004"),
        ("accepting a gift from a supplier", "POL-005"),
    ],
)
def test_best_match_comes_from_the_expected_policy(index, query, policy_id):
    assert index.search(query)[0].policy_id == policy_id


def test_match_carries_the_four_required_fields(index):
    match = index.search("accepting gifts")[0]
    assert match.policy_id == "POL-005"
    assert match.policy_title == "Gifts and Hospitality"
    assert match.source_filename == "gifts_and_hospitality.md"
    assert match.excerpt in (POLICIES / match.source_filename).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "query",
    ["parental leave entitlement", "travel expense reimbursement", "laptop replacement", "", "the of and"],
)
def test_unrelated_or_empty_query_returns_nothing(index, query):
    assert index.search(query) == []


def test_top_k_limits_results(index):
    assert len(index.search("concern", top_k=2)) == 2


def test_missing_policy_folder_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_passages(tmp_path / "nope")


def test_policy_without_an_id_is_an_error(tmp_path):
    (tmp_path / "bad.md").write_text("title: X\n\n## A\ntext", encoding="utf-8")
    with pytest.raises(ValueError, match="bad.md"):
        load_passages(tmp_path)


def test_weak_matches_are_dropped_next_to_a_strong_one(index):
    # The retaliation section also mentions a "new concern" but is not about submitting one.
    assert {m.policy_id for m in index.search("how to submit a new concern")} == {"POL-002"}
