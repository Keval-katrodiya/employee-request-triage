"""Business rules that decide whether a request is complete.

The LLM proposes the extracted values. This module checks them against the
original text and applies the required-information rules, so neither depends on
the model's judgement.
"""

import re

from triage_agent.retrieval import terms
from triage_agent.schemas import Category, ExtractedInfo

# Words that say nothing about the subject of a concern or a policy question.
GENERIC_TERMS = terms(
    "approximate certain concern employee explain general help issue know matter need please "
    "problem question report request situation something submit tell want work workplace"
)

# Wording that places something in time: "two weeks ago", "4 May", "03/04/2026".
PERIOD = re.compile(
    r"""\b(?:
        today|yesterday|tonight
        | (?:day|week|weekend|fortnight|month|quarter|year|morning|afternoon|evening|night)s?
        | (?:mon|tues|wednes|thurs|fri|satur|sun)days?
        | jan(?:uary)?|feb(?:ruary)?|apr(?:il)?|june?|july?|aug(?:ust)?|sept?(?:ember)?
        | oct(?:ober)?|nov(?:ember)?|dec(?:ember)?
        | spring|summer|autumn|winter|q[1-4]
        | (?:19|20)\d\d | \d{1,2}[/.-]\d{1,2}
    )\b""",
    re.IGNORECASE | re.VERBOSE,
)
# These months are also ordinary words, so only the capitalised form counts.
MONTH_WORDS = re.compile(r"\b(?:March|Mar|May)\b")

MISSING_PROMPTS = {
    "concern_description": "a short description of the concern",
    "incident_period": "the approximate date or period when it happened",
    "case_reference_or_submission_period": (
        "the case or reference number, or the approximate date you submitted the original request"
    ),
    "policy_topic": "the policy topic or question you need guidance on",
    "request_purpose": (
        "whether you want to report a new concern, follow up on an earlier one, "
        "or ask about a policy"
    ),
}


def is_period(value: str) -> bool:
    return bool(PERIOD.search(value) or MONTH_WORDS.search(value))


def is_case_number(value: str) -> bool:
    """The reference itself comes last, as in "CBU-1042" or "case 1042"."""
    *label, reference = value.split()
    if not re.search(r"\d", reference) or any(is_period(word) for word in label):
        return False
    return not re.fullmatch(r"q[1-4]|\d{1,4}[/.-]\d{1,2}(?:[/.-]\d{2,4})?", reference, re.IGNORECASE)


def unsupported_numbers(guidance: str, sources: list[str], policy_ids: set[str]) -> set[str]:
    """Return numbers in the guidance that appear in none of the sources.

    An invented deadline or amount is the most harmful thing the LLM can add.
    """
    for policy_id in policy_ids:
        guidance = guidance.replace(policy_id, "")
    guidance = re.sub(r"^\s*\d+[.)]\s", "", guidance, flags=re.MULTILINE)  # list numbering
    return set(re.findall(r"\d+", guidance)) - set(re.findall(r"\d+", " ".join(sources)))


def is_specific(value: str | None) -> bool:
    return bool(value and terms(value) - GENERIC_TERMS)


def question_as_topic(request: str, info: ExtractedInfo) -> ExtractedInfo:
    """Fall back to the employee's own question when no usable topic was extracted.

    The rule asks for an identifiable topic or question, so a specific question
    is enough even when the LLM fails to name its topic.
    """
    if not is_specific(info.policy_topic) and is_specific(request):
        return info.model_copy(update={"policy_topic": request})
    return info


def find_missing(category: Category, info: ExtractedInfo) -> list[str]:
    """Return the names of required items that the request does not contain."""
    if category is Category.NEW_REQUEST:
        missing = []
        if not is_specific(info.concern_description):
            missing.append("concern_description")
        if not info.incident_period:
            missing.append("incident_period")
        return missing
    if category is Category.FOLLOW_UP:
        if info.case_reference or info.submission_period:
            return []
        return ["case_reference_or_submission_period"]
    if category is Category.POLICY_GUIDANCE:
        return [] if is_specific(info.policy_topic) else ["policy_topic"]
    return ["request_purpose"]


def _quoted_from(request: str, value: str) -> bool:
    words = [re.escape(word) for word in value.split()]
    if not words:
        return False
    return bool(re.search(r"(?<!\w)" + r"\s+".join(words) + r"(?!\w)", request, re.IGNORECASE))


def _close_to(request: str, value: str) -> bool:
    words = terms(value)
    return bool(words) and len(words & terms(request)) / len(words) >= 0.6


def keep_grounded(request: str, info: ExtractedInfo) -> ExtractedInfo:
    """Drop extracted values that the request does not support.

    Dates and case numbers must appear word for word and look like a date or a
    case number. Descriptions and topics may be lightly reworded, so most of
    their words must appear.
    """
    kept = {}
    for field, value in info.model_dump(exclude_none=True).items():
        if field in ("concern_description", "policy_topic"):
            supported = _close_to(request, value)
        else:
            supported = _quoted_from(request, value)
        if field == "case_reference":
            supported = supported and is_case_number(value)
        elif field in ("incident_period", "submission_period"):
            supported = supported and is_period(value)
        if supported:
            kept[field] = value
    return ExtractedInfo(**kept)
