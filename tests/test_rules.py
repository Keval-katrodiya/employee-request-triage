import pytest

from triage_agent.rules import find_missing, keep_grounded
from triage_agent.schemas import Category, ExtractedInfo


def missing(category, **fields):
    return find_missing(category, ExtractedInfo(**fields))


def test_new_request_needs_description_and_period():
    assert missing(Category.NEW_REQUEST) == ["concern_description", "incident_period"]
    assert missing(Category.NEW_REQUEST, concern_description="conflict of interest in procurement") == ["incident_period"]
    assert missing(Category.NEW_REQUEST, incident_period="last week") == ["concern_description"]
    assert missing(
        Category.NEW_REQUEST,
        concern_description="conflict of interest in procurement",
        incident_period="last week",
    ) == []


def test_follow_up_needs_either_reference_or_submission_period():
    assert missing(Category.FOLLOW_UP) == ["case_reference_or_submission_period"]
    assert missing(Category.FOLLOW_UP, case_reference="CBU-1042") == []
    assert missing(Category.FOLLOW_UP, submission_period="two weeks ago") == []


def test_incident_date_does_not_satisfy_follow_up():
    assert missing(Category.FOLLOW_UP, incident_period="in March") == ["case_reference_or_submission_period"]


def test_policy_guidance_needs_a_topic():
    assert missing(Category.POLICY_GUIDANCE) == ["policy_topic"]
    assert missing(Category.POLICY_GUIDANCE, policy_topic="conflicts of interest") == []


@pytest.mark.parametrize("vague", ["a concern", "some workplace issue", "the policy", "a problem at work"])
def test_generic_wording_does_not_count_as_information(vague):
    assert "concern_description" in missing(Category.NEW_REQUEST, concern_description=vague)
    assert missing(Category.POLICY_GUIDANCE, policy_topic=vague) == ["policy_topic"]


def test_values_the_user_never_wrote_are_dropped():
    request = "I reported a conflict of interest two weeks ago."
    kept = keep_grounded(
        request,
        ExtractedInfo(
            concern_description="conflict of interest",
            case_reference="CBU-1042",
            submission_period="Two  weeks ago",
            incident_period="1 March",
            policy_topic="parental leave",
        ),
    )
    assert kept == ExtractedInfo(concern_description="conflict of interest", submission_period="Two  weeks ago")


def test_partial_case_number_is_not_accepted():
    kept = keep_grounded("My case is CBU-10425.", ExtractedInfo(case_reference="CBU-1042"))
    assert kept.case_reference is None


def test_light_paraphrase_of_a_description_is_accepted():
    kept = keep_grounded(
        "My manager awarded a contract to her brother's company last month.",
        ExtractedInfo(concern_description="manager awarding a contract to brother's company"),
    )
    assert kept.concern_description
