"""Measure the real workflow on four dimensions: quality, latency, reliability and cost.

    python evaluation/run_system_evaluation.py                 # 5 normal runs + 3 runs with an injected failure
    python evaluation/run_system_evaluation.py --runs 2 --faults 1

Uses the real Gemini API, the real embedding model and FAISS, on the synthetic corpus (no PubMed).
Every run stops at the human-approval pause. This script never submits a decision, so no email can be sent.
Checkpoints and traces go to a temporary folder, and LangSmith is switched off for the duration.

Recovery is measured by injection: in the "fault" runs the first Gemini call raises the same
TransientError as a real HTTP 503, and every later call goes to the real API.
"""

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT_DIR = ROOT / "evaluation"

QUESTION = "What do the eligible synthetic trials report about metformin and cardiovascular outcomes?"
EXPECTED_DECISIONS = {"INCLUDE": 3, "EXCLUDE": 4, "NEEDS_REVIEW": 1}
EXPECTED_COUNTS = ["12/120", "20/120", "24/160", "16/160", "6/80", "7/80"]
AGENT_NODES = {
    "synthetic_retrieval": "Search (FAISS RAG)",
    "eligibility": "Eligibility",
    "summarizer": "Summarizer",
    "critic": "Critic",
}


def run_once(workflow, traces_dir: Path, inject_fault: bool) -> dict:
    from app.services import llm
    from app.services.retry import TransientError

    real_call = llm._call_gemini
    if inject_fault:
        pending = [True]

        def flaky(*args, **kwargs):
            if pending:
                pending.pop()
                raise TransientError("Injected Gemini API 503 (evaluation)")
            return real_call(*args, **kwargs)

        llm._call_gemini = flaky

    started = time.perf_counter()
    try:
        run_id = workflow.start(QUESTION, "evaluation@example.com", use_pubmed=False)
    finally:
        llm._call_gemini = real_call
    seconds = time.perf_counter() - started

    state, approval_request = workflow.snapshot(run_id)
    events = [json.loads(line) for line in
              (traces_dir / f"{run_id}.jsonl").read_text(encoding="utf-8").splitlines()]
    calls = [e for e in events if e.get("name") == "gemini.generate_content" and e.get("status", "ok") == "ok"]
    node_seconds = {label: 0.0 for label in AGENT_NODES.values()}
    for e in events:
        if e["event"] == "node" and e.get("name") in AGENT_NODES:
            node_seconds[AGENT_NODES[e["name"]]] += e["duration_ms"] / 1000

    decisions = [d["decision"] for d in state.get("screening_results", {}).get("synthetic", [])]
    report = state.get("report_body", "")
    return {
        "injected_fault": inject_fault,
        "provider": "gemini",
        "models": dict(Counter(e.get("model", "not recorded") for e in calls)),  # model -> successful calls
        "completed": approval_request is not None,
        "critic_pass": state.get("critic_status") == "PASS",
        "screening_correct": {k: decisions.count(k) for k in EXPECTED_DECISIONS} == EXPECTED_DECISIONS,
        "event_counts_correct": bool(report) and all(c in report for c in EXPECTED_COUNTS),
        "no_email_before_approval": state.get("email_status", "not_sent") == "not_sent",
        "seconds": round(seconds, 2),
        "agent_seconds": {k: round(v, 2) for k, v in node_seconds.items()},
        "retries": sum(e["event"] == "retry" for e in events),
        "critic_revisions": state.get("revision_count", 0),
        "llm_calls": len(calls),
        "prompt_tokens": sum(e.get("prompt_tokens") or 0 for e in calls),
        "output_tokens": sum(e.get("output_tokens") or 0 for e in calls),
        "errors": state.get("errors", []),
    }


def models_used(results: list) -> str:
    total = Counter()
    for result in results:
        total.update(result.get("models", {}))
    return ", ".join(f"`{model}` ({count} calls)" for model, count in total.most_common()) or "none"


def ratio(good: int, total: int) -> str:
    return f"{good}/{total} ({100 * good / total:.0f}%)" if total else "not measured"


def render(results: list, model: str) -> str:
    normal = [r for r in results if not r["injected_fault"]]
    faults = [r for r in results if r["injected_fault"]]
    done = [r for r in normal if r["completed"]]
    lines = [
        "# System evaluation: quality, latency, reliability, cost",
        "",
        f"Generated {datetime.now().astimezone().isoformat(timespec='seconds')} by "
        "`python evaluation/run_system_evaluation.py`.",
        f"Real runs against `{model}` on the 8 synthetic abstracts: {len(normal)} normal runs and "
        f"{len(faults)} runs with one injected Gemini 503. Every run stopped at human approval; no email was sent.",
        f"Provider: Gemini. Models that answered: {models_used(results)}. The models used by each run are in the JSON results.",
        "",
        "## 1. Quality",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Task success (report ready for human approval) | {ratio(len(done), len(normal))} |",
        f"| Factual correctness (all 6 event counts correct, in runs that produced a report) | {ratio(sum(r['event_counts_correct'] for r in done), len(done))} |",
        f"| Correct screening (3 include, 4 exclude, 1 needs review) | {ratio(sum(r['screening_correct'] for r in normal), len(normal))} |",
        f"| Critic PASS (runs that produced a report) | {ratio(sum(r['critic_pass'] for r in done), len(done))} |",
        f"| Constraint: nothing emailed before approval | {ratio(sum(r['no_email_before_approval'] for r in results), len(results))} |",
        "",
        "## 2. Latency",
        "",
        "Normal runs that completed, excluding the time a human takes to approve. "
        "The slowest run can include loading the embedding model for the first time.",
        "",
        "| Measurement | Median | Fastest | Slowest |",
        "|---|---|---|---|",
    ]

    def row(label, values):
        if values:
            lines.append(f"| {label} | {statistics.median(values):.2f} s | {min(values):.2f} s | {max(values):.2f} s |")

    row("**End to end**", [r["seconds"] for r in done])
    for label in AGENT_NODES.values():
        row(label, [r["agent_seconds"][label] for r in done])

    lines += [
        "",
        "## 3. Reliability",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Failure rate, normal runs | {ratio(len(normal) - len(done), len(normal))} |",
        f"| Failures caused by Gemini 503 'high demand' | {ratio(sum(any('Gemini API 503' in e for e in r['errors']) for r in normal if not r['completed']), len(normal) - len(done))} |",
        f"| Failed runs that stopped safely (no report offered, no email) | {ratio(sum(r['no_email_before_approval'] for r in results if not r['completed']), sum(not r['completed'] for r in results))} |",
        f"| Retries during normal runs | {sum(r['retries'] for r in normal)} |",
        f"| Critic revisions during normal runs | {sum(r['critic_revisions'] for r in normal)} |",
        f"| Recovery rate after an injected Gemini 503 | {ratio(sum(r['completed'] for r in faults), len(faults))} |",
        "",
        "## 4. Cost",
        "",
        "Token counts are the ones reported by the Gemini API for successful calls.",
        "",
        "| Metric | Average per completed workflow |",
        "|---|---|",
    ]
    if done:
        mean = lambda key: statistics.mean(r[key] for r in done)
        lines += [
            f"| Gemini calls | {mean('llm_calls'):.1f} |",
            f"| Input tokens | {mean('prompt_tokens'):,.0f} |",
            f"| Output tokens | {mean('output_tokens'):,.0f} |",
            f"| Total tokens | {mean('prompt_tokens') + mean('output_tokens'):,.0f} |",
            "| API cost as run | 0 (Gemini free tier). On a paid plan: tokens x the provider's current price |",
        ]
    lines += [
        "",
        "## Scope of these numbers",
        "",
        "- Small sample, one question, one machine, one day. They show how the system behaves; they are not a benchmark.",
        "- Live PubMed is excluded so that the input is identical in every run.",
        "- Recovery is measured for a single transient failure. Failed calls rotate through the configured backup models, 3 attempts per model. If every model stays unavailable, the run stops safely.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=5, help="normal runs")
    parser.add_argument("--faults", type=int, default=3, help="runs with one injected Gemini 503")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="folder for the report and the JSON results")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="screener-eval-", ignore_cleanup_errors=True) as tmp:
        # Set before importing the app: .env never overrides variables that already exist.
        os.environ["RUNTIME_DIR"] = str(Path(tmp) / "runtime")
        os.environ["TRACES_DIR"] = str(Path(tmp) / "traces")
        os.environ["GMAIL_TOKEN_PATH"] = str(Path(tmp) / "no-token.json")
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        os.environ["LLM_PROVIDER"] = "gemini"

        from app.config import get_settings
        from app.orchestration.runner import Workflow

        settings = get_settings()
        if not settings.gemini_api_key:
            sys.exit("GEMINI_API_KEY is not set. This evaluation measures real Gemini calls.")

        results = []
        plan = [False] * args.runs + [True] * args.faults
        workflow = Workflow()
        try:
            for number, inject in enumerate(plan, 1):
                result = run_once(workflow, settings.traces_dir, inject)
                results.append(result)
                print(f"run {number}/{len(plan)}  {'injected 503' if inject else 'normal':12}  "
                      f"{'completed' if result['completed'] else 'FAILED':9}  {result['seconds']:6.1f}s  "
                      f"retries={result['retries']}  models={', '.join(result['models']) or 'none'}  "
                      f"{'; '.join(result['errors'])}", flush=True)
                if number < len(plan):
                    time.sleep(5)  # stay under the free-tier rate limit
        finally:
            workflow.close()

        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "system_evaluation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        (args.out / "system_evaluation.md").write_text(render(results, settings.gemini_model), encoding="utf-8")
        print(f"\nWrote {args.out / 'system_evaluation.md'}")


if __name__ == "__main__":
    main()
