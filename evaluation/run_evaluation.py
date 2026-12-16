"""Run the test suite and build the evaluation table from the ACTUAL results.

    python evaluation/run_evaluation.py

Writes evaluation/evaluation_results.json and evaluation/evaluation_table.md.
"""

import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def run_pytest() -> list:
    """Return [(test id, outcome)] for every unit test that pytest executed."""
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "junit.xml"
        subprocess.run([sys.executable, "-m", "pytest", "-q", f"--junitxml={report}"], cwd=ROOT)
        results = []
        for case in ET.parse(report).iter("testcase"):
            outcome = "passed"
            for child in case:
                if child.tag in ("failure", "error"):
                    outcome = "failed"
                    break
                if child.tag == "skipped":
                    outcome = "skipped"
            test_file = case.get("classname").split(".")[-1] + ".py"
            results.append((f"{test_file}::{case.get('name')}", outcome))
        return results


def main() -> int:
    cases = json.loads((HERE / "test_cases.json").read_text(encoding="utf-8"))
    results = run_pytest()

    scenarios = []
    for case in cases:
        matched = [(name, outcome) for name, outcome in results
                   if any(name == t or name.startswith(t + "[") for t in case["tests"])]
        passed = sum(outcome == "passed" for _, outcome in matched)
        if not matched:
            actual = "NOT RUN"
        elif passed == len(matched):
            actual = f"PASS ({passed}/{len(matched)} tests)"
        else:
            actual = f"FAIL ({passed}/{len(matched)} tests passed)"
        scenarios.append({"scenario": case["scenario"], "expected": case["expected"],
                          "actual": actual, "lesson": case["lesson"]})

    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "note": "Unit tests. Gemini, PubMed and Gmail are mocked; live checks are run separately.",
        "total": len(results),
        "passed": sum(o == "passed" for _, o in results),
        "failed": sum(o == "failed" for _, o in results),
        "skipped": sum(o == "skipped" for _, o in results),
        "scenarios": scenarios,
    }
    (HERE / "evaluation_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = ["# Evaluation results", "",
             f"Generated {summary['generated_at']} by `python evaluation/run_evaluation.py`. "
             f"{summary['passed']} of {summary['total']} unit tests passed, {summary['failed']} failed. "
             "External services are mocked in these tests.", "",
             "| Scenario | Expected behavior | Actual result | Lesson learned |", "|---|---|---|---|"]
    lines += [f"| {s['scenario']} | {s['expected']} | {s['actual']} | {s['lesson']} |" for s in scenarios]
    (HERE / "evaluation_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n{summary['passed']} passed, {summary['failed']} failed, {summary['skipped']} skipped")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
