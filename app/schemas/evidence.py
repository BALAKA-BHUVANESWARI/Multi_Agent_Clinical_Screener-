"""Schemas for the structured outputs of the Eligibility, Summarizer and Critic agents."""

from typing import List, Literal, Optional

from pydantic import BaseModel, field_validator

from app.schemas.research import SourceType

NOT_REPORTED = "Not reported in the abstract."


# ---------------------------------------------------------------- Eligibility

class ScreeningDecision(BaseModel):
    record_id: str
    source_type: SourceType
    decision: Literal["INCLUDE", "EXCLUDE", "NEEDS_REVIEW"]
    reason: str
    failed_rules: List[str] = []
    missing_information: List[str] = []
    supporting_text: List[str] = []
    sample_size: Optional[int] = None
    decided_by: Literal["rules", "rules+llm"] = "rules"


class ScopeAssessment(BaseModel):
    """What the LLM may say about ONE ambiguous record. It does not make the decision."""

    record_id: str
    randomized: Literal["yes", "no", "unclear"]
    human: Literal["yes", "no", "unclear"]
    population_match: Literal["yes", "no", "unclear"]   # adults with type 2 diabetes
    treatment_match: Literal["yes", "no", "unclear"]    # metformin is a studied treatment
    outcome_match: Literal["yes", "no", "unclear"]      # cardiovascular outcome
    total_sample_size: Optional[int] = None
    sample_size_quote: str = ""
    explanation: str = ""


class ScopeAssessmentBatch(BaseModel):
    assessments: List[ScopeAssessment]


# ----------------------------------------------------------------- Summarizer

class StudyExtraction(BaseModel):
    record_id: str
    study_design: str = NOT_REPORTED
    sample_size: str = NOT_REPORTED
    population: str = NOT_REPORTED
    treatment: str = NOT_REPORTED
    comparator: str = NOT_REPORTED
    primary_outcome: str = NOT_REPORTED
    follow_up: str = NOT_REPORTED
    event_counts: str = NOT_REPORTED
    confidence_intervals: str = NOT_REPORTED
    p_values: str = NOT_REPORTED

    @field_validator("study_design", "sample_size", "population", "treatment", "comparator", "primary_outcome",
                     "follow_up", "event_counts", "confidence_intervals", "p_values")
    @classmethod
    def normalise_not_reported(cls, value: str) -> str:
        # LLMs vary the punctuation and case of this phrase; the Critic and report rely on one spelling.
        if " ".join(value.split()).strip(" .!'\"").lower() in ("", "not reported in the abstract", "not reported"):
            return NOT_REPORTED
        return value


class SummaryOutput(BaseModel):
    studies: List[StudyExtraction]
    synthesis: str
    limitations: List[str]


class EvidenceRow(StudyExtraction):
    """An extraction plus the citation fields, which come from code and not from the LLM."""

    source_type: SourceType
    title: str
    publication_year: Optional[int] = None
    citation: str
    url: str = ""


# --------------------------------------------------------------------- Critic

class CriticIssue(BaseModel):
    check: str
    severity: Literal["critical", "minor"] = "critical"
    source_type: str = ""
    record_id: str = ""
    detail: str


class LLMCriticOutput(BaseModel):
    issues: List[CriticIssue]


class CriticResult(BaseModel):
    status: Literal["PASS", "REVISE", "FAIL"]
    issues: List[CriticIssue] = []
    revision_required: bool = False
    revision_count: int = 0
