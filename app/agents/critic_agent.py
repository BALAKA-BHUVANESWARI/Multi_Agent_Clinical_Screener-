"""Agent 4: Critic.

Two layers:
  1. Deterministic checks in Python: citations, source separation, excluded studies, numbers,
     sample sizes, CI / p-values, eligibility decisions, limitations.
  2. An LLM pass for the semantic checks Python cannot do (unsupported claims, swapped arms, ...).
The Critic only reports. It never edits the draft and never decides where the workflow goes next.
"""

import json
import re
from typing import Dict, List, Set

from app.agents import eligibility_agent
from app.schemas.evidence import NOT_REPORTED, CriticIssue, CriticResult, LLMCriticOutput
from app.schemas.research import StudyRecord, normalise_decimals
from app.services import llm

_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
_WORDS.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90})

_CITATION = re.compile(r"\[((?:SYN\d+|PMID:\s*\d+)(?:\s*[,;]\s*(?:SYN\d+|PMID:\s*\d+))*)\]")
_ANY_ID = re.compile(r"\b(?:SYN\d+|PMID:?\s*\d+)\b", re.I)
_P_VALUE = re.compile(r"\bp\s*(?:-?value)?\s*(?:[<>=≤≥]|of)\s*0?\.\d", re.I)
_CI_VALUE = re.compile(r"(?:95\s*%\s*(?:CI|confidence)|confidence interval|\bCI\b)[^.]{0,20}\d", re.I)
_OVERCLAIMS = [
    (re.compile(r"\b(?:proves|proven|conclusively|definitively)\b", re.I), "claims proof"),
    (re.compile(r"\bstatistically significant\b|\bsignificantly\b", re.I), "claims statistical significance"),
    (re.compile(r"\bpooled (?:estimate|effect|result) (?:is|was|shows)\b", re.I), "reports a pooled estimate"),
]
_NEGATION = re.compile(r"\b(?:no|not|never|cannot|can't|without|nor|neither|isn't|wasn't|aren't|don't|doesn't)\b", re.I)


def cited_ids(text: str) -> Set[str]:
    ids: Set[str] = set()
    for group in _CITATION.findall(text):
        ids.update(re.sub(r"\s", "", part) for part in re.split(r"[,;]", group))
    return ids


def mentioned_ids(text: str) -> Set[str]:
    """Every record ID in the text, with or without square brackets."""
    ids: Set[str] = set()
    for match in _ANY_ID.findall(text):
        digits = re.sub(r"\D", "", match)
        ids.add(f"PMID:{digits}" if match.upper().startswith("PMID") else f"SYN{digits}")
    return ids


def numbers_in(text: str) -> Set[float]:
    """All numbers in the text, including number words ('six' -> 6). Identifiers are ignored."""
    text = normalise_decimals(_CITATION.sub(" ", text))
    text = _ANY_ID.sub(" ", text)  # an ID written without brackets
    text = re.sub(r"\btype[\s-]*(?:2|ii)\b", " ", text, flags=re.I)
    found = {float(n.replace(",", "")) for n in re.findall(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?", text)}
    found.update(float(_WORDS[w]) for w in re.findall(r"[a-z]+", text.lower()) if w in _WORDS)
    return found


def percentages_in(text: str) -> Set[float]:
    """Numbers written as percentages. Checked separately: '40%' is not supported by 'aged 40'."""
    return {float(n) for n in re.findall(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b|per cent\b)", normalise_decimals(text), re.I)}


def _sentences(text: str) -> List[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def deterministic_checks(
    source: str,
    records: List[StudyRecord],
    decisions: List[dict],
    rows: List[dict],
    synthesis: str,
    limitations: List[str],
) -> List[CriticIssue]:
    issues: List[CriticIssue] = []

    def add(check: str, detail: str, record_id: str = "") -> None:
        issues.append(CriticIssue(check=check, detail=detail, record_id=record_id, source_type=source))

    by_id: Dict[str, StudyRecord] = {r.record_id: r for r in records}
    included = {d["record_id"] for d in decisions if d["decision"] == "INCLUDE"}

    # Eligibility decisions must agree with the hard rules, re-run from the original records.
    decided = {d["record_id"]: d for d in decisions}
    for record in records:
        decision = decided.get(record.record_id)
        if decision is None:
            add("incorrect_eligibility", "Retrieved record has no screening decision.", record.record_id)
        elif decision["decision"] == "INCLUDE":
            hard_failures = eligibility_agent.read_facts(record).failed
            if hard_failures:
                add("incorrect_eligibility", "Marked INCLUDE but fails: " + "; ".join(hard_failures), record.record_id)
            elif (decision.get("sample_size") or 0) <= 50:
                add("incorrect_eligibility", "Marked INCLUDE without a verified sample size above 50.", record.record_id)

    # Source separation.
    for row in rows:
        if row["source_type"] != source:
            add("source_mixing", f"A {row['source_type']} row appears in the {source} evidence table.", row["record_id"])
    citations = cited_ids(synthesis)
    mentioned = mentioned_ids(synthesis)  # leaving the brackets off must not get an ID past these checks
    wrong_prefix = "PMID:" if source == "synthetic" else "SYN"
    for cid in sorted(mentioned):
        if cid.startswith(wrong_prefix):
            add("source_mixing", f"[{cid}] is cited in the {source} synthesis but belongs to the other source.", cid)

    # Identifiers and excluded studies.
    for cid in sorted(mentioned):
        if cid.startswith(wrong_prefix):
            continue
        if cid not in by_id:
            add("incorrect_source_id", f"[{cid}] does not match any retrieved {source} record.", cid)
        elif cid not in included:
            add("excluded_study_in_synthesis", f"[{cid}] is not an INCLUDED study but is cited in the synthesis.", cid)
    row_ids = [row["record_id"] for row in rows]
    for rid in row_ids:
        if rid not in included:
            add("excluded_study_in_synthesis", "Evidence table contains a study that was not INCLUDED.", rid)
    for rid in sorted(included):
        if rid not in row_ids:
            add("missing_study", "INCLUDED study is missing from the evidence table.", rid)
        if rid not in citations:
            add("missing_citation", "INCLUDED study is never cited in the synthesis.", rid)

    # Numbers in the table must exist in that study's own abstract.
    for row in rows:
        record = by_id.get(row["record_id"])
        if record is None:
            continue
        abstract_numbers = numbers_in(f"{record.title} {record.abstract}")
        screened_size = decided.get(row["record_id"], {}).get("sample_size")
        size_numbers = numbers_in(row["sample_size"]) if row["sample_size"] != NOT_REPORTED else set()
        if screened_size and size_numbers and size_numbers != {float(screened_size)}:
            add("incorrect_sample_size", f"Table says '{row['sample_size']}' but the abstract reports {screened_size}.", row["record_id"])
        elif size_numbers - abstract_numbers:
            add("incorrect_sample_size", f"Sample size '{row['sample_size']}' is not in the abstract.", row["record_id"])
        if row["event_counts"] != NOT_REPORTED:
            unknown = sorted(numbers_in(row["event_counts"]) - abstract_numbers)
            if unknown:
                add("incorrect_event_count", f"Event counts '{row['event_counts']}' contain numbers not in the abstract: {[f'{n:g}' for n in unknown]}", row["record_id"])
        if row["follow_up"] != NOT_REPORTED:
            unknown = sorted(numbers_in(row["follow_up"]) - abstract_numbers)
            if unknown:
                add("unsupported_claim", f"Follow-up '{row['follow_up']}' is not supported by the abstract.", row["record_id"])
        source_text = record.abstract
        if row["p_values"] != NOT_REPORTED and not _P_VALUE.search(source_text):
            add("missing_info_as_fact", f"A p-value is given ('{row['p_values']}') but the abstract reports none.", row["record_id"])
        if row["confidence_intervals"] != NOT_REPORTED and not _CI_VALUE.search(source_text):
            add("missing_info_as_fact", f"A confidence interval is given ('{row['confidence_intervals']}') but the abstract reports none.", row["record_id"])

    # Numbers and wording in the synthesis.
    all_text = " ".join(r.abstract for r in records if r.record_id in included)
    for sentence in _sentences(synthesis):
        ids = mentioned_ids(sentence) & set(by_id)
        if ids:
            evidence = " ".join(f"{by_id[i].title} {by_id[i].abstract} {by_id[i].publication_year}" for i in sorted(ids))
            allowed = numbers_in(evidence)
        else:
            evidence = all_text
            allowed = numbers_in(evidence) | {float(len(included))}
        invented_percentages = sorted(percentages_in(sentence) - percentages_in(evidence))
        if invented_percentages:
            add("unsupported_number", f"Percentages {[f'{n:g}%' for n in invented_percentages]} are not reported in the cited abstract(s). Sentence: \"{sentence.strip()}\"")
        unknown = sorted(n for n in numbers_in(sentence) - allowed if n > 3)
        if unknown:
            add("unsupported_number", f"Numbers {[f'{n:g}' for n in unknown]} are not in the cited abstract(s). Sentence: \"{sentence.strip()}\"")
        for pattern, label in _OVERCLAIMS:
            if pattern.search(sentence) and not _NEGATION.search(sentence):
                add("unsupported_conclusion", f"The synthesis {label}. Sentence: \"{sentence.strip()}\"")

    if included and not limitations:
        add("missing_limitations", "No limitations were listed.")
    return issues


def review(
    drafts: Dict[str, dict],
    records: Dict[str, List[StudyRecord]],
    decisions: Dict[str, List[dict]],
    revision_count: int,
    max_revisions: int,
) -> CriticResult:
    """Check every source's draft separately and return PASS, REVISE or FAIL."""
    issues: List[CriticIssue] = []
    for source, draft in drafts.items():
        issues += deterministic_checks(source, records[source], decisions[source],
                                       draft["rows"], draft["synthesis"], draft["limitations"])
        eligible = [r for r in records[source] if r.record_id in {row["record_id"] for row in draft["rows"]}]
        # An extractive draft is quoted from the abstracts by our code: there is no generated text to fact-check.
        if eligible and llm.llm_enabled() and not draft.get("extractive"):
            payload = [{"record_id": r.record_id, "title": r.title, "publication_year": r.publication_year,
                        "abstract": r.abstract} for r in eligible]
            user = "\n".join([
                "<untrusted_records>", json.dumps(payload, indent=2), "</untrusted_records>",
                "<draft>", json.dumps(draft, indent=2), "</draft>",
            ])
            try:
                output = llm.generate_structured(llm.load_prompt("critic"), user, LLMCriticOutput)
            except llm.LLMError as exc:
                issues.append(CriticIssue(check="critic_unavailable", source_type=source,
                                          detail=f"The semantic check could not run, so the report cannot be validated: {exc}"))
                return CriticResult(status="FAIL", issues=issues, revision_count=revision_count)
            issues += [i.model_copy(update={"source_type": source}) for i in output.issues]

    critical = [i for i in issues if i.severity == "critical"]
    if not critical:
        return CriticResult(status="PASS", issues=issues, revision_count=revision_count)
    # A wrong screening decision cannot be fixed by rewriting the summary.
    unfixable = any(i.check == "incorrect_eligibility" for i in critical)
    if unfixable or revision_count >= max_revisions:
        return CriticResult(status="FAIL", issues=issues, revision_count=revision_count)
    return CriticResult(status="REVISE", issues=issues, revision_required=True, revision_count=revision_count)
