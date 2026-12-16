"""The measurements behind the Dashboard page: tool calls, correctness, hallucinations, CPU and database."""

import importlib.util
from datetime import datetime, timezone

import pytest

from app.config import get_settings
from app.schemas.evidence import NOT_REPORTED, SummaryOutput
from app.services import approval_service, llm, metrics, observability, quality, system_stats
from app.services.retry import TransientError
from tests.conftest import QUESTION, RECIPIENT


def call(name, status=None, duration_ms=1000, ts="2026-12-16T10:00:00+00:00"):
    event = {"event": "tool_call", "name": name, "duration_ms": duration_ms, "ts": ts}
    return {**event, "status": status} if status else event


def retry(error):
    return {"event": "retry", "tool": "llm", "error": error, "ts": "2026-12-16T10:00:00+00:00"}


# ------------------------------------------------------- tool calls and latency

def test_a_failed_gemini_call_is_logged_as_failed(monkeypatch):
    from google import genai
    from google.genai import errors

    class Models:
        def generate_content(self, **kwargs):
            raise errors.ServerError(503, {"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}})

    class Client:
        def __init__(self, **kwargs):
            self.models = Models()

    monkeypatch.setattr(genai, "Client", Client)
    observability.set_run_id("failed-call")
    try:
        with pytest.raises(TransientError):
            llm._call_gemini("system", "user", SummaryOutput, "some-model")
    finally:
        observability.set_run_id("no-run")
    events = metrics.load_events("failed-call")
    assert [(c["service"], c["ok"]) for c in metrics.tool_calls(events)] == [("Gemini", False)]
    assert metrics.measure_run(events)["ai_calls"] == 0


def test_a_failure_is_counted_once_even_though_it_also_caused_a_retry():
    events = [call("gemini.generate_content", "error"), retry("Gemini API 503: busy"), call("gemini.generate_content", "ok")]
    assert sorted(c["ok"] for c in metrics.tool_calls(events)) == [False, True]


def test_older_traces_get_their_gemini_failures_from_the_retries():
    events = [retry("Gemini API 503: busy"), retry("Invalid structured output for SummaryOutput"), call("gemini.generate_content")]
    assert sorted(c["ok"] for c in metrics.tool_calls(events)) == [False, True]


def test_calls_failures_and_response_time_per_service():
    calls = metrics.tool_calls([
        call("gemini.generate_content", "ok", 2000), call("gemini.generate_content", "ok", 4000),
        call("gemini.generate_content", "error", 100), call("pubmed.esearch.fcgi", "ok", 500),
        call("faiss.build_index", "ok", 9000),  # setup work, not a tool call
    ])
    assert metrics.service_stats(calls) == [
        {"service": "Gemini", "calls": 3, "failed": 1, "median_s": 3.0, "slowest_s": 4.0},
        {"service": "PubMed search", "calls": 1, "failed": 0, "median_s": 0.5, "slowest_s": 0.5},
    ]


def test_throughput_counts_the_last_24_hours():
    old, new = "2026-12-14T09:00:00+00:00", "2026-12-16T09:00:00+00:00"
    traces = [[call("gemini.generate_content", "ok", ts=new), call("faiss.search", "ok", ts=new)],
              [call("gemini.generate_content", "ok", ts=old)]]
    calls = [c for events in traces for c in metrics.tool_calls(events)]
    now = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)
    assert metrics.throughput(traces, calls, now) == {"runs_24h": 1, "api_calls_24h": 1}


def test_time_per_step_is_the_median_over_runs():
    def node(name, ms, status="ok"):
        return {"event": "node", "name": name, "status": status, "duration_ms": ms}

    traces = [[node("summarizer", 2000), node("summarizer", 1000), node("critic", 500)],
              [node("summarizer", 7000), node("critic", 1500), node("human_approval", 5, "interrupted")],
              [node("summarizer", 4000)]]
    assert metrics.step_times(traces) == [{"step": "Summarizer agent", "seconds": 4.0}, {"step": "Critic agent", "seconds": 1.0}]


def test_runs_without_a_pubmed_search_do_not_count_towards_its_time():
    step = {"event": "node", "name": "pubmed_retrieval", "status": "ok"}
    off = [{**step, "duration_ms": 1}]
    on = [call("pubmed.esearch.fcgi", "ok"), {**step, "duration_ms": 4000}]
    assert metrics.step_times([off, off, on]) == [{"step": "Search: PubMed", "seconds": 4.0}]
    assert metrics.step_times([off]) == []


def test_usage_per_model():
    def answer(model, ms, tokens):
        return {**call("gemini.generate_content", "ok", ms), "model": model, "prompt_tokens": tokens, "output_tokens": 10}

    traces = [[answer("flash", 1000, 100), answer("flash", 3000, 100)], [answer("backup", 5000, 50)]]
    assert metrics.model_stats(traces) == [
        {"model": "flash", "calls": 2, "median_s": 2.0, "tokens": 220},
        {"model": "backup", "calls": 1, "median_s": 5.0, "tokens": 60},
    ]


# ------------------------------------------- answer correctness, hallucinations

def finished_run(event_counts="Metformin: 12/120; Placebo: 20/120", synthesis=None, **summary):
    dataset = quality.load_dataset()
    abstract = ("This trial enrolled 240 adults aged 40 to 75 years, 120 per arm. The outcome occurred in "
                "12 participants receiving metformin and 20 receiving placebo at 18 months.")
    return {
        "report_body": "report",
        "screening_results": {"synthetic": [{"record_id": k, "decision": v} for k, v in dataset["screening"].items()]},
        "evidence_table": {"synthetic": [
            {"record_id": "SYN001", "sample_size": "240", "event_counts": event_counts, "follow_up": "18 months"},
            {"record_id": "SYN002", "sample_size": NOT_REPORTED, "event_counts": "24 of 160 vs 16 of 160", "follow_up": NOT_REPORTED},
            {"record_id": "SYN008", "sample_size": NOT_REPORTED, "event_counts": "6/80 and 7/80", "follow_up": NOT_REPORTED},
        ]},
        "synthesis": {"synthetic": {
            "text": synthesis or "Events occurred in 12 versus 20 participants [SYN001].", "limitations": [], **summary}},
        "synthetic_results": {"records": [
            {"record_id": "SYN001", "title": "Trial", "abstract": abstract, "publication_year": 2019},
            {"record_id": "SYN002", "title": "Trial", "abstract": "Events occurred in 24 of 160 and 16 of 160.", "publication_year": 2022},
            {"record_id": "SYN008", "title": "Trial", "abstract": "Six events of 80 and seven of 80.", "publication_year": 2020},
        ]},
    }


def test_a_run_with_every_answer_right():
    assert quality.check_answers(finished_run(), quality.load_dataset()) == {
        "screening_correct": 8, "screening_total": 8, "counts_correct": 6, "counts_total": 6}


def test_a_wrong_event_count_and_a_wrong_decision_lower_the_score():
    state = finished_run(event_counts="Metformin: 12/120; Placebo: 21/120")
    state["screening_results"]["synthetic"][5]["decision"] = "INCLUDE"
    result = quality.check_answers(state, quality.load_dataset())
    assert (result["screening_correct"], result["counts_correct"]) == (7, 5)


@pytest.mark.parametrize("text", ["12/120", "12 of 120", "12 out of 120", "12 / 120"])
def test_event_counts_are_recognised_however_they_are_written(text):
    assert quality.counts_in(text) == {"12/120"}


def test_a_run_that_stopped_early_or_ran_without_ai_is_not_scored():
    stopped = finished_run()
    del stopped["report_body"]
    assert quality.check_answers(stopped, quality.load_dataset()) is None
    offline = finished_run(synthesis="OFFLINE MODE: no language model was used.")
    assert quality.check_answers(offline, quality.load_dataset()) is None
    assert quality.check_numbers(offline) is None


def test_numbers_that_are_in_the_abstracts_are_not_hallucinations():
    result = quality.check_numbers(finished_run())
    assert result["unsupported"] == 0 and result["checked"] > 8


def test_an_invented_number_is_a_hallucination():
    state = finished_run(synthesis="Events occurred in 12 versus 20 participants [SYN001]. A further 977 had a stroke [SYN001].")
    assert quality.check_numbers(state)["unsupported"] == 1


def test_an_age_does_not_support_an_invented_percentage():
    state = finished_run(synthesis="Events fell by 40% with metformin [SYN001].")
    assert quality.check_numbers(state) == {"checked": quality.check_numbers(finished_run())["checked"] - 1, "unsupported": 1}


def test_quoted_abstracts_are_not_counted_as_ai_text():
    assert quality.check_numbers(finished_run(extractive=True)) is None


def test_the_test_dataset_matches_the_abstracts(by_id):
    dataset = quality.load_dataset()
    assert set(dataset["screening"]) == set(by_id)
    assert {q["expected"] for q in dataset["retrieval"]} == set(by_id)
    included = {record_id for record_id, label in dataset["screening"].items() if label == "INCLUDE"}
    assert set(dataset["event_counts"]) == included


def test_an_evaluation_is_summarised_into_one_history_row():
    path = quality.DATASET_PATH.with_name("evaluate.py")
    spec = importlib.util.spec_from_file_location("evaluate_script", path)
    evaluate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluate)

    def answers(counts_correct):
        return {"screening_correct": 8, "screening_total": 8, "counts_correct": counts_correct, "counts_total": 6}

    row = evaluate.summarise("new prompt", {"model": "some-model"}, [
        {"completed": True, "seconds": 20.0, "tokens": 4000, "answers": answers(6), "numbers": {"checked": 10, "unsupported": 0}},
        {"completed": True, "seconds": 30.0, "tokens": 6000, "answers": answers(5), "numbers": {"checked": 12, "unsupported": 1}},
        {"completed": False, "seconds": 5.0, "tokens": 0, "answers": None, "numbers": None},
    ], hits=7, questions=8)
    assert row.pop("date")
    assert row == {
        "label": "new prompt", "model": "some-model", "runs": 3, "reports": 2,
        "screening_right": 2, "event_counts_right": 1, "numbers_checked": 22, "numbers_unsupported": 1,
        "retrieval_hits": 7, "retrieval_questions": 8, "median_seconds": 25.0, "tokens_per_run": 5000,
    }


# ------------------------------------- the human, the machine and the databases

def test_human_intervention_counts_rejections_and_change_requests(workflow, fake_llm, fake_retrieval, sent_emails):
    for action in ("approve", "reject", None):
        run_id = workflow.start(QUESTION, RECIPIENT)
        if action:
            _, request = workflow.snapshot(run_id)
            workflow.decide(run_id, action, request["version_hash"])
    data = metrics.collect(workflow)
    assert data["human"] == {"reviewed": 2, "intervened": 1}
    assert data["answers"] == {"runs": 3, "correct": 42, "total": 42}
    assert data["hallucinations"]["reports"] == 3 and data["hallucinations"]["unsupported"] == 0


@pytest.mark.parametrize("with_runs", [False, True])
def test_the_dashboard_page_renders(workflow, fake_llm, fake_retrieval, sent_emails, monkeypatch, with_runs):
    from streamlit.testing.v1 import AppTest

    if with_runs:
        workflow.start(QUESTION, RECIPIENT)
    monkeypatch.setattr(system_stats, "SAMPLE_SECONDS", 0.01)
    app = AppTest.from_file(str(quality.DATASET_PATH.parents[1] / "app" / "ui.py"), default_timeout=90)
    app.session_state["page"] = "8. Dashboard"
    app.run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Infrastructure", "AI", "Agents", "Evaluation", "Technologies"]
    labels = {tile.label for tile in app.metric}
    assert {"CPU usage", "Hallucination rate", "Answer correctness", "Cost per request"} <= labels
    assert ("Tool-call success rate" in labels) == with_runs
    assert sent_emails == []


def test_cpu_and_memory_readings_are_sensible_or_absent():
    readings = system_stats.machine()
    assert set(readings) == set(system_stats.UNKNOWN)
    for key in ("cpu_percent", "memory_percent"):
        assert readings[key] is None or 0 <= readings[key] <= 100
    assert readings["app_memory_mb"] is None or readings["app_memory_mb"] > 1


def test_a_reading_that_fails_shows_as_unknown(monkeypatch):
    def broken():
        raise OSError("no counters here")

    monkeypatch.setattr(system_stats, "_windows", broken)
    monkeypatch.setattr(system_stats, "_linux", broken)
    assert system_stats.machine() == system_stats.UNKNOWN


def test_database_size_and_query_time():
    assert system_stats.databases() == []  # nothing has been saved yet
    approval_service.record_decision("run1", "approve", "hash", RECIPIENT)
    [audit] = system_stats.databases()
    assert audit["name"] == "Approvals and emails" and audit["size_mb"] > 0 and audit["query_ms"] >= 0
    assert (get_settings().runtime_dir / "audit.sqlite").exists()
