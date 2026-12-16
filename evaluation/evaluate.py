"""Score the current prompts, model, retrieval settings and workflow against the test dataset.

    python evaluation/evaluate.py --label "shorter summarizer prompt"

Runs the real workflow on the eight test abstracts (real Gemini calls, a few minutes), compares the results
with the known answers in evaluation/dataset.json and adds one row to evaluation/history.json. The Dashboard
page shows the rows side by side, so you can see whether a change made the AI better or worse.

Every run stops at the human-approval pause and nothing is ever approved, so no email can be sent.
Run data goes to a temporary folder: your saved runs are not touched.
"""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def prompts_fingerprint(contents: dict) -> str:
    """A short id that changes whenever any prompt changes. `contents` maps file name to bytes."""
    digest = hashlib.sha256()
    for name in sorted(contents):
        digest.update(name.encode() + b"\0" + contents[name].replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()[:7]


def current_commit() -> str:
    try:
        result = subprocess.run(["git", "rev-parse", "--short=7", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def retrieval_hits(dataset: dict, top: int = 3) -> int:
    """For how many test questions the vector search puts the right abstract in its first `top` results."""
    from app.retrieval import vector_store

    store = vector_store.get_store()
    return sum(item["expected"] in [r.record_id for r in store.search(item["query"], top)]
               for item in dataset["retrieval"])


def run_once(workflow, dataset: dict) -> dict:
    from app.services import metrics, quality

    started = time.perf_counter()
    run_id = workflow.start(dataset["question"], "evaluation@example.com", use_pubmed=False)
    seconds = time.perf_counter() - started
    state, request = workflow.snapshot(run_id)
    measured = metrics.measure_run(metrics.load_events(run_id))
    done = request is not None
    return {
        "completed": done,
        "seconds": seconds,
        "tokens": measured["prompt_tokens"] + measured["output_tokens"],
        "models": measured["model_used"],
        "answers": quality.check_answers(state, dataset) if done else None,
        "numbers": quality.check_numbers(state) if done else None,
        "errors": state.get("errors", []),
    }


def summarise(label: str, config: dict, results: list, hits: int, questions: int) -> dict:
    """One row of the history, from the individual runs."""
    done = [r for r in results if r["completed"]]
    answers = [r["answers"] for r in done if r["answers"]]
    numbers = [r["numbers"] for r in done if r["numbers"]]
    return {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": label,
        **config,
        "runs": len(results),
        "reports": len(done),
        "screening_right": sum(a["screening_correct"] == a["screening_total"] for a in answers),
        "event_counts_right": sum(a["counts_correct"] == a["counts_total"] for a in answers),
        "numbers_checked": sum(n["checked"] for n in numbers),
        "numbers_unsupported": sum(n["unsupported"] for n in numbers),
        "retrieval_hits": hits,
        "retrieval_questions": questions,
        "median_seconds": round(statistics.median(r["seconds"] for r in done), 1) if done else None,
        "tokens_per_run": round(statistics.mean(r["tokens"] for r in done)) if done else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True, help='what is different this time, e.g. "new summarizer prompt"')
    parser.add_argument("--runs", type=int, default=5, help="how many times to run the workflow (default 5)")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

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
        from app.services import quality

        settings = get_settings()
        if not settings.gemini_api_key:
            sys.exit("GEMINI_API_KEY is not set. This evaluation measures real Gemini calls.")
        prompts = {path.name: path.read_bytes() for path in (ROOT / "app" / "prompts").glob("*.txt")}
        config = {
            "commit": current_commit(),
            "model": settings.gemini_model,
            "backup_models": list(settings.gemini_fallback_models),
            "prompts": prompts_fingerprint(prompts),
            "embedding_model": settings.embedding_model,
            "top_k": settings.rag_top_k,
        }

        dataset = quality.load_dataset()
        questions = len(dataset["retrieval"])
        hits = retrieval_hits(dataset)
        print(f"Retrieval: the right abstract was in the top 3 for {hits} of {questions} questions", flush=True)

        results = []
        workflow = Workflow()
        try:
            for number in range(1, args.runs + 1):
                result = run_once(workflow, dataset)
                results.append(result)
                answers = result["answers"]
                score = (f"{answers['screening_correct'] + answers['counts_correct']}/"
                         f"{answers['screening_total'] + answers['counts_total']} answers right") if answers else "no report"
                print(f"run {number}/{args.runs}  {result['seconds']:6.1f}s  {score}  {'; '.join(result['errors'])}", flush=True)
                if number < args.runs:
                    time.sleep(5)  # stay under the free-tier rate limit
        finally:
            workflow.close()

        row = summarise(args.label, config, results, hits, questions)
        history = quality.load_history()
        history.append(row)
        quality.HISTORY_PATH.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved to {quality.HISTORY_PATH}")
    print("Open the Dashboard page, Evaluation tab, to compare it with the earlier rows.")


if __name__ == "__main__":
    main()
