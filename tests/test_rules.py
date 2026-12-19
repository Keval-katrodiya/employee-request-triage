import pytest

from triage_agent.rules import find_missing, keep_grounded, unsupported_numbers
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


@pytest.mark.parametrize(
    "period",
    ["two weeks ago", "Last week", "on 4 May", "in May", "yesterday", "early October", "2026-03-04", "03/04/2026", "Q3"],
)
def test_dates_and_periods_are_accepted(period):
    kept = keep_grounded(f"It happened {period}, I think.", ExtractedInfo(incident_period=period))
    assert kept.incident_period == period


@pytest.mark.parametrize("text", ["received an update", "recently", "at some point", "I may have", "a decision"])
def test_text_that_is_not_a_time_is_not_accepted_as_a_period(text):
    kept = keep_grounded(f"Well, {text} it.", ExtractedInfo(submission_period=text, incident_period=text))
    assert kept == ExtractedInfo()


@pytest.mark.parametrize("text", ["2 documents", "2 weeks ago", "4 May", "May 2026", "03/04/2026", "Q3"])
def test_quantities_and_dates_are_not_case_numbers(text):
    assert keep_grounded(f"I sent {text} in.", ExtractedInfo(case_reference=text)).case_reference is None


@pytest.mark.parametrize("text", ["CBU-1042", "case 1042", "#1042", "HR/2026/17", "CBU-2026-15"])
def test_case_numbers_are_accepted(text):
    assert keep_grounded(f"It is {text}.", ExtractedInfo(case_reference=text)).case_reference == text


def test_numbers_that_the_sources_do_not_contain_are_found():
    sources = ["Updates are given every 15 business days.", "My case is CBU-1042."]
    assert unsupported_numbers("Expect news in 15 days on CBU-1042, see POL-003.", sources, {"POL-003"}) == set()
    assert unsupported_numbers("Expect news within 30 days.", sources, {"POL-003"}) == {"30"}
