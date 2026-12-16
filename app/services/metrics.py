"""Numbers for the Dashboard page: infrastructure, AI and agent metrics.

Everything is computed from what the app already records: the local trace of each run, its saved
state and the audit database. Nothing here calls a model or the network.
"""

import json
import statistics
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from app.config import get_settings
from app.services import approval_service, quality

MAX_RUNS = 200
RETRIEVAL_NODES = ("pubmed_retrieval", "synthetic_retrieval")

SERVICES = {
    "gemini.generate_content": "Gemini",
    "pubmed.esearch.fcgi": "PubMed search",
    "pubmed.efetch.fcgi": "PubMed fetch",
    "faiss.search": "Vector search (FAISS)",
    "gmail.messages.send": "Gmail send",
}
LOCAL_SERVICES = {"Vector search (FAISS)"}

STEPS = {
    "pubmed_retrieval": "Search: PubMed",
    "synthetic_retrieval": "Search: local abstracts",
    "eligibility": "Eligibility agent",
    "summarizer": "Summarizer agent",
    "critic": "Critic agent",
}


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


def _gemini_answers(events: List[dict]) -> List[dict]:
    """Gemini calls that got a response. (Calls logged before the status field existed were all successful.)"""
    return [e for e in events if e["event"] == "tool_call" and e.get("name") == "gemini.generate_content"
            and e.get("status", "ok") == "ok"]


def measure_run(events: List[dict]) -> Dict[str, Any]:
    """What one run cost in time, calls and tokens, read from its trace."""
    nodes = [e for e in events if e["event"] == "node"]
    calls = _gemini_answers(events)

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
        "steps": sum(e["status"] == "ok" for e in nodes),
    }


def tool_calls(events: List[dict]) -> List[dict]:
    """Every tool call in one run: which service, whether it worked, how long it took and when."""
    logged = [e for e in events if e["event"] == "tool_call" and e.get("name") in SERVICES]
    calls = [{"service": SERVICES[e["name"]], "ok": e.get("status", "ok") == "ok",
              "seconds": (e.get("duration_ms") or 0) / 1000, "ts": e.get("ts", "")} for e in logged]

    gemini = [e for e in logged if e["name"] == "gemini.generate_content"]
    if not any("status" in e for e in gemini):
        # Older traces did not log a failed Gemini call itself, only the retry that followed it.
        calls += [{"service": "Gemini", "ok": False, "seconds": None, "ts": e.get("ts", "")} for e in events
                  if e["event"] == "retry" and e.get("tool") == "llm"
                  and not e.get("error", "").startswith("Invalid structured output")]
    return calls


def service_stats(calls: List[dict]) -> List[dict]:
    """Per service: calls, failures and response time of the calls that worked."""
    rows = []
    for service in SERVICES.values():
        mine = [c for c in calls if c["service"] == service]
        if not mine:
            continue
        times = [c["seconds"] for c in mine if c["ok"]]
        rows.append({
            "service": service, "calls": len(mine), "failed": sum(not c["ok"] for c in mine),
            "median_s": round(statistics.median(times), 2) if times else None,
            "slowest_s": round(max(times), 2) if times else None,
        })
    return rows


def step_times(traces: List[List[dict]]) -> List[dict]:
    """Seconds each step of the workflow takes in a typical run (median over runs)."""
    per_step: Dict[str, List[float]] = {}
    for events in traces:
        totals: Dict[str, float] = {}
        searched_pubmed = any(e["event"] == "tool_call" and str(e.get("name", "")).startswith("pubmed.") for e in events)
        for e in events:
            if e["event"] == "node" and e["status"] == "ok" and e["name"] in STEPS:
                if e["name"] == "pubmed_retrieval" and not searched_pubmed:
                    continue  # switched off (or answered from the cache), so there was nothing to time
                totals[e["name"]] = totals.get(e["name"], 0) + e["duration_ms"] / 1000
        for name, seconds in totals.items():
            per_step.setdefault(name, []).append(seconds)
    return [{"step": label, "seconds": round(statistics.median(per_step[name]), 1)}
            for name, label in STEPS.items() if name in per_step]


def model_stats(traces: List[List[dict]]) -> List[dict]:
    by_model: Dict[str, List[dict]] = {}
    for events in traces:
        for e in _gemini_answers(events):
            by_model.setdefault(e.get("model") or "not recorded", []).append(e)
    return [{
        "model": model, "calls": len(calls),
        "median_s": round(statistics.median((e.get("duration_ms") or 0) / 1000 for e in calls), 1),
        "tokens": sum((e.get("prompt_tokens") or 0) + (e.get("output_tokens") or 0) for e in calls),
    } for model, calls in sorted(by_model.items(), key=lambda item: -len(item[1]))]


def throughput(traces: List[List[dict]], calls: List[dict], now: datetime) -> Dict[str, int]:
    since = now - timedelta(hours=24)

    def recent(timestamp: str) -> bool:
        return bool(timestamp) and datetime.fromisoformat(timestamp) >= since

    return {
        "runs_24h": sum(bool(events) and recent(events[0].get("ts", "")) for events in traces),
        "api_calls_24h": sum(recent(c["ts"]) for c in calls if c["service"] not in LOCAL_SERVICES),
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
    """Everything the Dashboard shows about the saved runs. `runs` is newest first."""
    runs, traces, states = [], [], []
    for run_id in workflow.list_runs(limit=MAX_RUNS):
        state, request = workflow.snapshot(run_id)
        events = load_events(run_id)
        decisions = [d["decision"] for found in (state.get("screening_results") or {}).values() for d in found]
        runs.append({
            "run_id": run_id,
            "question": state.get("research_question", ""),
            "status": status_of(state, request),
            "screened": len(decisions),
            "needs_review": decisions.count("NEEDS_REVIEW"),
            **measure_run(events),
        })
        traces.append(events)
        states.append(state)

    calls = [call for events in traces for call in tool_calls(events)]

    dataset = quality.load_dataset()
    answers = [found for found in (quality.check_answers(s, dataset) for s in states) if found]
    # Hallucinations are measured on what a human was actually asked to approve.
    numbers = [found for found in (quality.check_numbers(s) for s in states if s.get("report_body")) if found]

    reviewed = [kinds for kinds in approval_service.decisions_by_run(r["run_id"] for r in runs).values()
                if kinds & {"approve", "reject", "request_changes", "change_recipient"}]

    return {
        "runs": runs,
        "totals": totals(runs),
        "services": service_stats(calls),
        "steps": step_times(traces),
        "models": model_stats(traces),
        "throughput": throughput(traces, calls, datetime.now(timezone.utc)),
        "answers": {
            "runs": len(answers),
            "correct": sum(a["screening_correct"] + a["counts_correct"] for a in answers),
            "total": sum(a["screening_total"] + a["counts_total"] for a in answers),
        },
        "hallucinations": {
            "reports": len(numbers),
            "unsupported": sum(n["unsupported"] for n in numbers),
            "checked": sum(n["checked"] for n in numbers),
        },
        "human": {
            "reviewed": len(reviewed),
            "intervened": sum(bool(kinds & {"reject", "request_changes", "change_recipient"}) for kinds in reviewed),
        },
    }
