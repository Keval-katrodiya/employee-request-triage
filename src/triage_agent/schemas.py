"""Data models shared by the workflow, the MCP server and the LLM calls."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

DISCLAIMER = (
    "This recommendation is advisory. It is not a final decision and no action "
    "has been taken on any case."
)


class Category(StrEnum):
    NEW_REQUEST = "new_request"
    FOLLOW_UP = "existing_case_follow_up"
    POLICY_GUIDANCE = "policy_guidance"
    UNCLEAR = "other_or_unclear"


class Action(StrEnum):
    PROVIDE_GUIDANCE = "provide_policy_guidance"
    REQUEST_INFORMATION = "request_missing_information"
    FOLLOW_UP = "follow_up_existing_case"
    SUBMIT_NEW = "submit_new_request"


class PolicyMatch(BaseModel):
    """One passage returned by search_policy."""

    policy_id: str
    policy_title: str
    excerpt: str
    source_filename: str


class SearchResult(BaseModel):
    """Return value of search_policy. No match means an empty `results` list."""

    results: list[PolicyMatch]
    message: str


# The next three models are filled in by the LLM. Their descriptions are sent
# to it as part of the schema.


class Classification(BaseModel):
    reason: str = Field(description="One short sentence explaining the choice.")
    category: Category


class ExtractedInfo(BaseModel):
    """Details stated in the request. Anything not stated stays null."""

    # Code may leave fields out, but the LLM has to answer each one. Small
    # models otherwise skip fields that the request does contain.
    model_config = ConfigDict(
        json_schema_extra=lambda schema: schema.update(required=list(schema["properties"]))
    )

    concern_description: str | None = Field(
        None, description="What the concern is about, in the employee's words."
    )
    incident_period: str | None = Field(
        None, description="When the concern happened or was noticed, copied exactly."
    )
    case_reference: str | None = Field(
        None, description="Existing case or reference number, copied exactly."
    )
    submission_period: str | None = Field(
        None, description="When an earlier request was submitted, copied exactly."
    )
    policy_topic: str | None = Field(
        None, description="The policy subject being asked about, in the employee's words."
    )


class EvidenceAssessment(BaseModel):
    sufficient: bool = Field(description="True only if the passages answer the request.")
    guidance: str = Field(description="Two to four sentences based only on the passages.")
    cited_policy_ids: list[str] = Field(description="IDs of the policies the guidance relies on.")


class TriageResult(BaseModel):
    """The agent's final structured answer."""

    category: Category
    extracted_information: ExtractedInfo
    missing_information: list[str]
    recommended_action: Action
    guidance: str
    policy_references: list[PolicyMatch]
    policy_information_sufficient: bool | None = Field(
        description="None when the policies were not searched."
    )
    policy_retrieval_error: str | None
    disclaimer: str = DISCLAIMER
