"""Numbers for the Metrics page: speed, cost, reliability, approvals and email delivery.

Everything is computed from what the app already records: the local trace of each run, its saved
state and the audit database. Nothing here calls a model or the network.
"""

import json
import statistics
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from app.config import get_settings
from app.services import approval_service

MAX_RUNS = 200
RETRIEVAL_NODES = ("pubmed_retrieval", "synthetic_retrieval")


def load_events(run_id: str) -> List[dict]:
    try:
        lines = (get_settings().traces_dir / f"{run_id}.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    events = []
    for line in lines:
        try:
            events.append(json.loads(line))
        except ValueError:
            continue  # e.g. a half-written line from a process that was killed
    return events


def measure_run(events: List[dict]) -> Dict[str, Any]:
    """What one run cost in time, calls and tokens, read from its trace."""
    nodes = [e for e in events if e["event"] == "node"]
    calls = [e for e in events if e["event"] == "tool_call" and e.get("name") == "gemini.generate_content"]

    # From the start of the run to the first finished report. Time spent waiting for a human comes later.
    report_s = None
    report = next((e for e in nodes if e["name"] == "prepare_report" and e["status"] == "ok"), None)
    if report:
        started = datetime.fromisoformat(nodes[0]["ts"]) - timedelta(milliseconds=nodes[0]["duration_ms"])
        report_s = round((datetime.fromisoformat(report["ts"]) - started).total_seconds(), 1)

    # The two searches run in parallel, so retrieval takes as long as the slower one.
    searches = [e["duration_ms"] for e in nodes if e["name"] in RETRIEVAL_NODES and e["status"] == "ok"]

    models = list(dict.fromkeys(e["model"] for e in calls if e.get("model")))
    provider = next((e.get("provider") for e in events if e["event"] == "run_config"), "")
    if models:
        model_used = ", ".join(models)
    elif provider == "offline":
        model_used = "offline (no AI)"
    elif provider:
        model_used = "no AI answer"
    else:
        model_used = "not recorded"

    return {
        "model_used": model_used,
        "report_s": report_s,
        "retrieval_s": round(max(searches) / 1000, 1) if searches else None,
        "ai_s": round(sum(e.get("duration_ms") or 0 for e in calls) / 1000, 1),
        "ai_calls": len(calls),
        "prompt_tokens": sum(e.get("prompt_tokens") or 0 for e in calls),
        "output_tokens": sum(e.get("output_tokens") or 0 for e in calls),
        "retries": sum(e["event"] == "retry" for e in events),
        "revisions": sum(e["event"] == "route" and e.get("after") == "critiqued" and e.get("to") == "summarizer"
                         for e in events),
    }


def status_of(state: dict, request: Optional[dict]) -> str:
    if request is None:
        return (state.get("final_status") or "interrupted").replace("_", " ")
    if approval_service.is_expired(request.get("requested_at", "")):
        return "approval expired"
    return "waiting for approval"


def _median(values: List[float]) -> Optional[float]:
    return statistics.median(values) if values else None


def totals(runs: List[dict]) -> Dict[str, Any]:
    with_ai = [r for r in runs if r["ai_calls"]]
    prompt = sum(r["prompt_tokens"] for r in runs)
    output = sum(r["output_tokens"] for r in runs)

    settings = get_settings()
    cost_per_run = None  # unknown until prices are configured
    if with_ai and (settings.input_usd_per_1m or settings.output_usd_per_1m):
        cost_per_run = (prompt * settings.input_usd_per_1m + output * settings.output_usd_per_1m) / 1e6 / len(with_ai)

    decisions, deliveries = approval_service.outcome_counts(r["run_id"] for r in runs)
    return {
        "with_report": sum(r["report_s"] is not None for r in runs),
        "median_report_s": _median([r["report_s"] for r in runs if r["report_s"] is not None]),
        "median_retrieval_s": _median([r["retrieval_s"] for r in runs if r["retrieval_s"] is not None]),
        "median_ai_s": _median([r["ai_s"] for r in with_ai]),
        "ai_calls": sum(r["ai_calls"] for r in runs),
        "prompt_tokens": prompt,
        "output_tokens": output,
        "tokens_per_run": round((prompt + output) / len(with_ai)) if with_ai else None,
        "cost_per_run": cost_per_run,
        "retries": sum(r["retries"] for r in runs),
        "revisions": sum(r["revisions"] for r in runs),
        "screened": sum(r["screened"] for r in runs),
        "needs_review": sum(r["needs_review"] for r in runs),
        "decisions": decisions,
        "deliveries": deliveries,
    }


def collect(workflow) -> Dict[str, Any]:
    """{"runs": one dict per saved run, newest first, "totals": the same runs added up}"""
    runs = []
    for run_id in workflow.list_runs(limit=MAX_RUNS):
        state, request = workflow.snapshot(run_id)
        decisions = [d["decision"] for found in (state.get("screening_results") or {}).values() for d in found]
        runs.append({
            "run_id": run_id,
            "question": state.get("research_question", ""),
            "status": status_of(state, request),
            "screened": len(decisions),
            "needs_review": decisions.count("NEEDS_REVIEW"),
            **measure_run(load_events(run_id)),
        })
    return {"runs": runs, "totals": totals(runs)}
