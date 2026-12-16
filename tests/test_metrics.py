"""The numbers shown on the Metrics page."""

import json

import pytest

from app.config import get_settings
from app.services import metrics
from tests.conftest import QUESTION, RECIPIENT


def node(name, second, duration_ms, status="ok"):
    return {"ts": f"2026-12-16T10:00:{second}+00:00", "event": "node", "name": name,
            "status": status, "duration_ms": duration_ms}


def gemini_call(model, prompt_tokens, output_tokens, duration_ms):
    return {"event": "tool_call", "name": "gemini.generate_content", "model": model, "duration_ms": duration_ms,
            "prompt_tokens": prompt_tokens, "output_tokens": output_tokens}


def test_one_run_is_measured_from_its_trace():
    row = metrics.measure_run([
        node("input_validation", "01.000", 1000),          # so the run started at 10:00:00
        node("synthetic_retrieval", "02.500", 1200),
        node("pubmed_retrieval", "04.000", 2500),
        gemini_call("gemini-3.5-flash-lite", 1000, 200, 3000),
        {"event": "retry", "tool": "llm"},
        gemini_call("gemini-3.1-flash-lite", 500, 100, 2000),
        {"event": "route", "after": "critiqued", "to": "summarizer"},
        {"event": "route", "after": "critiqued", "to": "prepare_report"},
        node("prepare_report", "18.500", 40),
        node("prepare_report", "55.000", 40),              # a later version, after changes were requested
    ])
    assert row == {
        "model_used": "gemini-3.5-flash-lite, gemini-3.1-flash-lite",
        "report_s": 18.5, "retrieval_s": 2.5, "ai_s": 5.0, "ai_calls": 2,
        "prompt_tokens": 1500, "output_tokens": 300, "retries": 1, "revisions": 1, "steps": 5,
    }


@pytest.mark.parametrize("events,expected", [
    ([{"event": "run_config", "provider": "offline"}], "offline (no AI)"),
    ([{"event": "run_config", "provider": "gemini"}], "no AI answer"),
    ([], "not recorded"),
])
def test_model_column_when_no_model_answered(events, expected):
    assert metrics.measure_run(events)["model_used"] == expected


def test_broken_lines_in_a_trace_are_skipped():
    folder = get_settings().traces_dir
    folder.mkdir(parents=True)
    good = json.dumps({"event": "retry"})
    (folder / "abc.jsonl").write_text(good + '\n{"event": "no', encoding="utf-8")
    assert metrics.load_events("abc") == [{"event": "retry"}]
    assert metrics.load_events("a-run-with-no-trace") == []


def test_runs_approvals_and_emails_are_added_up(workflow, fake_llm, fake_retrieval, sent_emails):
    for action in ("approve", "reject", None):
        run_id = workflow.start(QUESTION, RECIPIENT)
        if action:
            _, request = workflow.snapshot(run_id)
            workflow.decide(run_id, action, request["version_hash"])

    report = metrics.collect(workflow)
    totals = report["totals"]
    assert [r["status"] for r in report["runs"]] == ["waiting for approval", "rejected", "sent"]
    assert totals["with_report"] == 3
    assert (totals["needs_review"], totals["screened"]) == (3, 24)
    assert totals["decisions"] == {"approve": 1, "reject": 1}
    assert totals["deliveries"] == {"sent": 1}


def test_no_runs_yet(workflow):
    report = metrics.collect(workflow)
    assert report["runs"] == [] and report["totals"]["median_report_s"] is None


def test_cost_is_only_estimated_from_prices_the_user_configures(monkeypatch):
    runs = [{"run_id": "a", "ai_calls": 2, "prompt_tokens": 1_000_000, "output_tokens": 500_000, "report_s": 20.0,
             "retrieval_s": 1.0, "ai_s": 5.0, "retries": 0, "revisions": 0, "screened": 8, "needs_review": 1}]
    assert metrics.totals(runs)["cost_per_run"] is None
    monkeypatch.setenv("GEMINI_INPUT_USD_PER_1M", "0.10")
    monkeypatch.setenv("GEMINI_OUTPUT_USD_PER_1M", "0.40")
    assert metrics.totals(runs)["cost_per_run"] == pytest.approx(0.30)
