"""How right the AI was, measured in two ways:

- answers: a run compared with the known results for the test abstracts (evaluation/dataset.json);
- hallucinations: numbers in the AI-written summary and table that are not in the source abstracts.

Both read a finished run's saved state. Nothing here calls a model.
"""

import json
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Set

from app.agents.critic_agent import _sentences, cited_ids, numbers_in, percentages_in
from app.config import PROJECT_ROOT
from app.schemas.evidence import NOT_REPORTED

DATASET_PATH = PROJECT_ROOT / "evaluation" / "dataset.json"
HISTORY_PATH = PROJECT_ROOT / "evaluation" / "history.json"


def load_history() -> List[Dict[str, Any]]:
    """Results of earlier evaluation runs, oldest first. Written by evaluation/evaluate.py."""
    try:
        return json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


@lru_cache(maxsize=1)
def load_dataset() -> Dict[str, Any]:
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def counts_in(text: str) -> Set[str]:
    """Event counts such as '12/120', however they are written ('12 of 120', '12 out of 120')."""
    return set(re.findall(r"\b\d+/\d+\b", re.sub(r"(\d+)\s*(?:/|out of|of)\s*(\d+)", r"\1/\2", text.lower())))


def check_answers(state: dict, dataset: Dict[str, Any]) -> Optional[Dict[str, int]]:
    """Compare one run with the known answers.

    None if the run has no report on the test abstracts to compare: it stopped early, or ran without AI.
    """
    summary = (state.get("synthesis") or {}).get("synthetic")
    if not state.get("report_body") or not summary or summary.get("text", "").startswith("OFFLINE MODE"):
        return None
    decisions = {d["record_id"]: d["decision"] for d in (state.get("screening_results") or {}).get("synthetic", [])}
    rows = {row["record_id"]: row for row in (state.get("evidence_table") or {}).get("synthetic", [])}
    screening = [decisions.get(record_id) == expected for record_id, expected in dataset["screening"].items()]
    counts = [count in counts_in(rows.get(record_id, {}).get("event_counts", ""))
              for record_id, expected in dataset["event_counts"].items() for count in expected]
    return {"screening_correct": sum(screening), "screening_total": len(screening),
            "counts_correct": sum(counts), "counts_total": len(counts)}


def check_numbers(state: dict) -> Optional[Dict[str, int]]:
    """Count the numbers the AI wrote, and how many of them are not in the abstracts it was given.

    Uses the same rules as the Critic: numbers up to 3 are ignored ("two trials"), and a percentage
    only counts as supported if the abstract reports it as a percentage. None if no AI-written text.
    """
    checked = unsupported = 0
    found = False
    for source, summary in (state.get("synthesis") or {}).items():
        rows = (state.get("evidence_table") or {}).get(source, [])
        if not rows or summary.get("extractive") or summary.get("text", "").startswith("OFFLINE"):
            continue
        found = True
        results = state.get("live_results" if source == "pubmed" else "synthetic_results") or {}
        texts = {r["record_id"]: f"{r['title']} {r['abstract']} {r.get('publication_year') or ''}"
                 for r in results.get("records", [])}
        included = [row["record_id"] for row in rows if row["record_id"] in texts]

        for sentence in _sentences(summary.get("text", "")):
            cited = sorted(cited_ids(sentence) & set(texts)) or included
            evidence = " ".join(texts[record_id] for record_id in cited)
            numbers = {n for n in numbers_in(sentence) if n > 3}
            percentages = percentages_in(sentence)
            wrong = (numbers - numbers_in(evidence) - {float(len(included))}) | (percentages - percentages_in(evidence))
            checked += len(numbers | percentages)
            unsupported += len(wrong)

        for row in rows:
            if row["record_id"] not in texts:
                continue
            allowed = numbers_in(texts[row["record_id"]])
            for field in ("sample_size", "event_counts", "follow_up"):
                value = row.get(field, NOT_REPORTED)
                if value == NOT_REPORTED:
                    continue
                numbers = {n for n in numbers_in(value) if n > 3}
                checked += len(numbers)
                unsupported += len(numbers - allowed)
    return {"checked": checked, "unsupported": unsupported} if found else None
