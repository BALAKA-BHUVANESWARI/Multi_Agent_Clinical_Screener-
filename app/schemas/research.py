"""Schemas for the incoming research question and retrieved records."""

import re
from typing import List, Literal, Optional

from pydantic import BaseModel, field_validator

SourceType = Literal["synthetic", "pubmed"]


class ResearchQuestion(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = " ".join((value or "").split())
        if not value:
            raise ValueError("The research question is empty.")
        if len(value) > 600:
            raise ValueError("The research question is too long (maximum 600 characters).")
        words = re.findall(r"[A-Za-z]{2,}", value)
        if len(words) < 3:
            raise ValueError(
                "The research question is too short or ambiguous. Please ask a full question, "
                "e.g. 'What do trials report about metformin and cardiovascular outcomes?'"
            )
        return value


class StudyRecord(BaseModel):
    """One retrieved study, from either PubMed or the synthetic dataset."""

    record_id: str                      # "SYN001" or "PMID:12345678"
    source_type: SourceType
    pmid: Optional[str] = None
    title: str
    publication_year: Optional[int] = None
    publication_date: str = ""
    publication_types: List[str] = []
    abstract: str
    url: str = ""
    similarity: Optional[float] = None  # only set for RAG results


class RetrievalResult(BaseModel):
    source_type: SourceType
    status: Literal["ok", "empty", "error", "skipped"]
    records: List[StudyRecord] = []
    query: str = ""
    search_date: str = ""
    date_range: str = ""
    error: str = ""
    saved_at: str = ""  # set when these records come from an earlier, saved search
