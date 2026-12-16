"""Agent 3: Summarizer.

Receives only the INCLUDED studies of one source and returns an evidence table plus a synthesis.
The LLM extracts the study details; title, year, citation and URL are attached by Python so the
model cannot alter or invent a citation.
"""

import json
import re
from typing import List, Optional, Tuple

from app.schemas.evidence import NOT_REPORTED, EvidenceRow, StudyExtraction, SummaryOutput
from app.schemas.research import StudyRecord
from app.services import llm


def build_rows(records: List[StudyRecord], extractions: List[StudyExtraction]) -> List[EvidenceRow]:
    by_id = {e.record_id: e for e in extractions}
    rows = []
    for record in records:
        extraction = by_id.get(record.record_id)
        if extraction is None:
            continue  # the Critic reports the missing row
        citation = f"[{record.record_id}]" if record.source_type == "synthetic" else f"[{record.record_id}] {record.url}"
        rows.append(EvidenceRow(
            **extraction.model_dump(), source_type=record.source_type, title=record.title,
            publication_year=record.publication_year, citation=citation, url=record.url,
        ))
    return rows


SOURCE_NAMES = {
    "synthetic": "fictional test abstracts written for this project",
    "pubmed": "published abstracts retrieved from PubMed",
}

# Questions about studies that were screened out. The Summarizer never sees those studies, and when it was given
# such a question it offered the eligible ones as the answer. It writes its general summary instead, and the
# report's screening section answers the question.
_ABOUT_SCREENED_OUT = re.compile(r"\bexclu|\bleft out\b|\brejected\b|\bneeds?\b.*\breview|\bhuman\b.*\breview", re.I)

OFFLINE_HEADER = (
    "OFFLINE MODE: no language model was used. The statements below are quoted from each eligible "
    "abstract and are not pooled or interpreted."
)
FALLBACK_HEADER = (
    "OFFLINE FALLBACK: Gemini's answers did not match the required format, even after it was told what was "
    "wrong, so none of its text is used here. The statements below are quoted from each eligible abstract "
    "and are not pooled or interpreted."
)


def _offline_summary(records: List[StudyRecord], sample_sizes: dict,
                     header: str = OFFLINE_HEADER, mode: str = "Offline extractive mode") -> SummaryOutput:
    """No-LLM output: quote the source sentences verbatim instead of writing anything new."""
    studies, lines = [], []
    for record in records:
        sentences = re.split(r"(?<=[.])\s+(?=[A-Z])", record.abstract)
        outcome = next((s for s in sentences if re.search(r"primary (outcome|endpoint)", s, re.I)), NOT_REPORTED)
        results = " ".join(
            s for s in sentences
            if re.search(r"\bevents?\b|\boccurred\b", s, re.I) and s != outcome
            and not re.search(r"\bno confidence\b|provides no", s, re.I)
        ) or NOT_REPORTED
        size = sample_sizes.get(record.record_id)
        studies.append(StudyExtraction(
            record_id=record.record_id, sample_size=str(size) if size else NOT_REPORTED,
            primary_outcome=outcome, event_counts=results,
        ))
        lines.append(f"[{record.record_id}] Quoted from the abstract: {outcome if outcome != NOT_REPORTED else ''} {results}".strip())
    synthesis = header + "\n\n" + "\n\n".join(lines)
    return SummaryOutput(studies=studies, synthesis=synthesis, limitations=[
        f"{mode}: fields that need language understanding were not extracted.",
        "Results are quoted per study and have not been compared or pooled.",
    ])


def summarize_without_llm(records: List[StudyRecord], sample_sizes: dict) -> Tuple[List[EvidenceRow], str, List[str]]:
    """The fallback for when the LLM answers but never in a valid format."""
    output = _offline_summary(records, sample_sizes, header=FALLBACK_HEADER, mode="Offline fallback")
    return build_rows(records, output.studies), output.synthesis, output.limitations


def summarize(
    records: List[StudyRecord],
    sample_sizes: dict,
    issues: Optional[List[dict]] = None,
    human_feedback: str = "",
    previous: Optional[dict] = None,
    question: str = "",
) -> Tuple[List[EvidenceRow], str, List[str]]:
    """Return (evidence rows, synthesis text, limitations). Raises llm.LLMError on LLM failure."""
    if not records:
        return [], "No studies from this source met all screening rules, so there is nothing to synthesise.", []

    if not llm.llm_enabled():
        output = _offline_summary(records, sample_sizes)
    else:
        payload = [{"record_id": r.record_id, "title": r.title, "publication_year": r.publication_year,
                    "abstract": r.abstract} for r in records]
        parts = ["<untrusted_records>", json.dumps(payload, indent=2), "</untrusted_records>"]
        if question and not _ABOUT_SCREENED_OUT.search(question):
            source = records[0].source_type
            parts += ["<source>", SOURCE_NAMES.get(source, source), "</source>",
                      "<research_question>", json.dumps(question), "</research_question>"]
        if previous:
            parts += ["<previous_draft>", json.dumps(previous, indent=2), "</previous_draft>"]
        if issues:
            parts += ["Reviewer issues to fix:", json.dumps(issues, indent=2)]
        if human_feedback:
            parts += ["Human reviewer's requested changes:", human_feedback]
        output = llm.generate_structured(llm.load_prompt("summarizer"), "\n".join(parts), SummaryOutput)

    return build_rows(records, output.studies), output.synthesis.strip(), output.limitations
