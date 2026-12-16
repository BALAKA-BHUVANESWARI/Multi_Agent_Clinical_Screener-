"""Builds the final report text deterministically from validated state. No LLM is involved here."""

import hashlib
import json
from datetime import datetime
from typing import List

from app.orchestration.state import ScreenerState
from app.schemas.evidence import NOT_REPORTED

LABELS = {"synthetic": "SYNTHETIC (fictional test fixtures - NOT medical evidence)",
          "pubmed": "LIVE PUBMED (real publications)"}
SOURCES = ["synthetic", "pubmed"]


def version_hash(recipient: str, subject: str, body: str) -> str:
    """Fingerprint of exactly what would be emailed. Changing any part changes the hash."""
    canonical = json.dumps({"recipient": recipient.strip().lower(), "subject": subject, "body": body},
                           ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_subject(question: str) -> str:
    short = question if len(question) <= 90 else question[:87] + "..."
    return f"[Literature screening] {short}"


def _cell(value) -> str:
    text = "-" if value in (None, "", NOT_REPORTED) else str(value)
    return " ".join(text.replace("|", "/").split())


def evidence_table_markdown(rows: List[dict]) -> str:
    if not rows:
        return "(no eligible studies)"
    lines = ["| Citation | Year | N | Events | Follow-up |", "|---|---|---|---|---|"]
    for row in rows:
        lines.append("| " + " | ".join(_cell(v) for v in [
            f"[{row['record_id']}]", row["publication_year"], row["sample_size"], row["event_counts"], row["follow_up"],
        ]) + " |")
    return "\n".join(lines)


def build_report(state: ScreenerState) -> str:
    out = ["CLINICAL TRIAL LITERATURE SCREENING REPORT",
           "Prototype output for an engineering assessment. This is not medical advice.", "",
           f"Research question: {state['research_question']}", ""]

    results = {"synthetic": state["synthetic_results"], "pubmed": state["live_results"]}
    for source in SOURCES:
        retrieval = results[source]
        out += ["=" * 72, f"SOURCE: {LABELS[source]}", "=" * 72]
        if retrieval.get("search_date"):
            out.append(f"Search date: {retrieval['search_date']}")
        if source == "pubmed" and retrieval.get("query"):
            out += [f"PubMed query: {retrieval['query']}", f"Date range: {retrieval.get('date_range', '')}"]
        if retrieval.get("saved_at"):
            when = datetime.fromisoformat(retrieval["saved_at"]).strftime("%d %B %Y, %H:%M UTC")
            out.append(f"Saved results: this exact search already ran on {when}. Those results were reused "
                       "and PubMed was not queried again.")
        if retrieval["status"] == "error":
            out += [f"RETRIEVAL FAILED: {retrieval['error']}",
                    "No evidence from this source is included. Nothing has been substituted for it.", ""]
            continue
        if retrieval["status"] == "skipped":
            out += ["This source was not searched in this run.", ""]
            continue
        if retrieval["status"] == "empty":
            out += ["The search completed and returned no records with abstracts.", ""]
            continue

        decisions = state["screening_results"].get(source, [])
        rows = state["evidence_table"].get(source, [])
        summary = state["synthesis"].get(source, {"text": "", "limitations": []})
        records = {r["record_id"]: r for r in retrieval["records"]}

        out += ["", "--- Plain-language synthesis ---", summary["text"], "",
                "--- Evidence table (included studies only) ---", evidence_table_markdown(rows), ""]
        for row in rows:
            out += [f"[{row['record_id']}] {row['title']} ({row['publication_year']})",
                    f"  Study design:         {row['study_design']}",
                    f"  Total sample size:    {row['sample_size']}",
                    f"  Population:           {row['population']}",
                    f"  Treatment:            {row['treatment']}",
                    f"  Comparator:           {row['comparator']}",
                    f"  Primary outcome:      {row['primary_outcome']}",
                    f"  Follow-up:            {row['follow_up']}",
                    f"  Event counts:         {row['event_counts']}",
                    f"  Confidence intervals: {row['confidence_intervals']}",
                    f"  P-values:             {row['p_values']}", ""]

        counts = {k: sum(d["decision"] == k for d in decisions) for k in ("INCLUDE", "EXCLUDE", "NEEDS_REVIEW")}
        out.append(f"--- Screening decisions: {counts['INCLUDE']} included, {counts['EXCLUDE']} excluded, "
                   f"{counts['NEEDS_REVIEW']} need review ---")
        for d in sorted(decisions, key=lambda d: d["record_id"]):
            record = records.get(d["record_id"], {})
            out.append(f"[{d['record_id']}] {d['decision']} - {record.get('title', '')}")
            if source == "pubmed":
                out.append(f"  Published: {record.get('publication_date') or 'date not available'} | {record.get('url', '')}")
            out.append(f"  Reason: {d['reason']}")
            for quote in d["supporting_text"]:
                out.append(f'  Source text: "{quote}"')
        out += ["", "--- Limitations ---"]
        out += [f"- {item}" for item in summary["limitations"]] or ["- No study was eligible for synthesis."]

        out += ["", "--- Citations ---"]
        for row in rows:
            if source == "synthetic":
                out.append(f"[{row['record_id']}] {row['title']} ({row['publication_year']}). Synthetic record, no PMID.")
            else:
                out.append(f"[{row['record_id']}] {row['title']} ({row['publication_year']}). {row['url']}")
        if not rows:
            out.append("(none)")
        out.append("")

    out += ["=" * 72, "VALIDATION AND GENERAL LIMITATIONS", "=" * 72,
            f"Critic status: {state.get('critic_status', 'not run')} (automatic revisions used: {state.get('revision_count', 0)})"]
    for issue in state.get("critic_issues", []):
        out.append(f"- {issue['severity']}: [{issue['check']}] {issue['detail']}")
    for error in state.get("errors", []):
        out.append(f"- Processing warning: {error}")
    out += ["- Screening is based on abstracts only. Full texts were not read.",
            "- The screening rules are assessment rules, not a clinical guideline.",
            "- PubMed results are limited to the top results of one automated query and are not a systematic review.",
            "- Synthetic and live findings are reported separately and must not be combined."]
    return "\n".join(out)
