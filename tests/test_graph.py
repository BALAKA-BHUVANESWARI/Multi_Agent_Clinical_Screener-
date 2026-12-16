"""Scenarios 12, 13 and 18: routing, revision limit, source separation, interrupted-run recovery."""

import threading

import pytest

from app.agents import critic_agent, search_agent
from app.orchestration.runner import Workflow
from app.orchestration.supervisor import route
from app.schemas.evidence import CriticIssue, LLMCriticOutput
from app.schemas.research import RetrievalResult, StudyRecord
from app.services import llm
from tests.conftest import QUESTION, RECIPIENT, good_summary

pytestmark = pytest.mark.usefixtures("fake_retrieval")


def bad_critique():
    return LLMCriticOutput(issues=[CriticIssue(check="unsupported_claim", detail="Not supported by the abstract.")])


# ------------------------------------------------------------ Supervisor routing

@pytest.mark.parametrize("state,expected", [
    ({"stage": "validated"}, ["pubmed_retrieval", "synthetic_retrieval"]),
    ({"stage": "invalid_input"}, "finalize"),
    ({"stage": "retrieved", "live_results": {"status": "error"}, "synthetic_results": {"status": "ok"}}, "eligibility"),
    ({"stage": "retrieved", "live_results": {"status": "error"}, "synthetic_results": {"status": "error"}}, "finalize"),
    ({"stage": "screened"}, "summarizer"),
    ({"stage": "summarized"}, "critic"),
    ({"stage": "critiqued", "critic_status": "PASS"}, "prepare_report"),
    ({"stage": "critiqued", "critic_status": "REVISE", "revision_count": 1}, "summarizer"),
    ({"stage": "critiqued", "critic_status": "REVISE", "revision_count": 2}, "finalize"),
    ({"stage": "critiqued", "critic_status": "FAIL"}, "finalize"),
    ({"stage": "report_ready"}, "human_approval"),
    ({"stage": "changes_requested"}, "summarizer"),
    ({"stage": "recipient_changed"}, "prepare_report"),
    ({"stage": "rejected"}, "finalize"),
    ({"stage": "approved", "approval_status": "approved", "approved_version_hash": "a", "report_version_hash": "a"}, "gmail_delivery"),
    ({"stage": "approved", "approval_status": "approved", "approved_version_hash": "a", "report_version_hash": "b"}, "human_approval"),
    ({"stage": "delivery_failed", "delivery_attempts": 1}, "human_approval"),
    ({"stage": "delivery_failed", "delivery_attempts": 3}, "finalize"),
    ({"stage": "delivery_uncertain"}, "finalize"),
])
def test_routing(state, expected):
    assert route(state) == expected


# --------------------------------------------------------------- full workflow

def test_normal_run_pauses_for_approval(workflow, fake_llm, sent_emails):
    run_id = workflow.start(QUESTION, RECIPIENT)
    state, request = workflow.snapshot(run_id)
    assert request is not None and request["recipient"] == RECIPIENT
    assert state["critic_status"] == "PASS"
    assert {r["record_id"] for r in state["eligible_studies"]["synthetic"]} == {"SYN001", "SYN002", "SYN008"}
    assert sent_emails == []


def test_report_contains_required_content(workflow, fake_llm):
    _, request = workflow.snapshot(workflow.start(QUESTION, RECIPIENT))
    body = request["body"]
    for text in ["12/120", "20/120", "24/160", "16/160", "6/80", "7/80", "[SYN001]", "[SYN002]", "[SYN008]",
                 "SYNTHETIC (fictional test fixtures - NOT medical evidence)", "LIVE PUBMED",
                 "3 included, 4 excluded, 1 need review", "Limitations", "Critic status: PASS"]:
        assert text in body, text


def test_retrieval_branches_run_in_parallel(workflow, fake_llm, monkeypatch):
    barrier = threading.Barrier(2, timeout=5)  # only opens if both branches are running at once
    synthetic, live = search_agent.retrieve_synthetic, search_agent.retrieve_live

    def wait_then(function):
        def wrapped(question):
            barrier.wait()
            return function(question)
        return wrapped

    monkeypatch.setattr(search_agent, "retrieve_synthetic", wait_then(synthetic))
    monkeypatch.setattr(search_agent, "retrieve_live", wait_then(live))
    _, request = workflow.snapshot(workflow.start(QUESTION, RECIPIENT))
    assert request is not None


def test_invalid_question_stops_before_retrieval(workflow):
    state, request = workflow.snapshot(workflow.start("hi", RECIPIENT))
    assert request is None and state["final_status"] == "invalid_input"
    assert "synthetic_results" not in state


def test_invalid_recipient_stops(workflow):
    state, _ = workflow.snapshot(workflow.start(QUESTION, "not-an-email"))
    assert state["final_status"] == "invalid_input"


def test_one_source_failing_is_disclosed_and_the_other_continues(workflow, fake_llm, monkeypatch):
    monkeypatch.setattr(search_agent, "retrieve_live", lambda q: RetrievalResult(
        source_type="pubmed", status="error", error="PubMed esearch.fcgi: Timeout"))
    _, request = workflow.snapshot(workflow.start(QUESTION, RECIPIENT))
    assert "RETRIEVAL FAILED: PubMed esearch.fcgi: Timeout" in request["body"]
    assert "12/120" in request["body"]


def test_both_sources_failing_stops_the_run(workflow, monkeypatch):
    for name, source in (("retrieve_live", "pubmed"), ("retrieve_synthetic", "synthetic")):
        monkeypatch.setattr(search_agent, name,
                            lambda q, s=source: RetrievalResult(source_type=s, status="error", error="down"))
    state, request = workflow.snapshot(workflow.start(QUESTION, RECIPIENT))
    assert request is None and state["final_status"] == "retrieval_failed"


def test_summarizer_llm_failure_stops_without_a_report(workflow, fake_llm):
    fake_llm.summaries = [llm.LLMError("Gemini API 429")]
    state, request = workflow.snapshot(workflow.start(QUESTION, RECIPIENT))
    assert request is None and state["final_status"] == "summary_failed"
    assert "report_body" not in state


def test_summary_in_the_wrong_format_falls_back_to_quoting_the_abstracts(workflow, fake_llm, sent_emails):
    fake_llm.summaries = [llm.LLMOutputError("Invalid structured output for SummaryOutput")]
    state, request = workflow.snapshot(workflow.start(QUESTION, RECIPIENT))
    assert request is not None, "the report is still offered to the human"
    assert "OFFLINE FALLBACK" in request["body"]
    assert "Events occurred in 24 of 160 participants assigned metformin" in request["body"]
    assert any("failed validation" in error for error in state["errors"])
    assert [name for name, _ in fake_llm.calls] == ["SummaryOutput"]  # nothing generated, so no semantic check
    assert sent_emails == []


def test_fallback_warning_goes_away_once_gemini_writes_a_valid_summary(workflow, fake_llm, sent_emails):
    fake_llm.summaries = [llm.LLMOutputError("Invalid structured output for SummaryOutput"), good_summary()]
    run_id = workflow.start(QUESTION, RECIPIENT)
    _, request = workflow.snapshot(run_id)
    workflow.decide(run_id, "request_changes", request["version_hash"], feedback="Write it in plain language")
    state, updated = workflow.snapshot(run_id)
    assert "The findings are mixed." in updated["body"] and "OFFLINE FALLBACK" not in updated["body"]
    assert not any("failed validation" in error for error in state["errors"])
    assert "failed validation" not in updated["body"]


def test_one_revision_then_pass(workflow, fake_llm):
    fake_llm.critiques = [bad_critique(), LLMCriticOutput(issues=[])]
    state, request = workflow.snapshot(workflow.start(QUESTION, RECIPIENT))
    assert request is not None
    assert state["critic_status"] == "PASS" and state["revision_count"] == 1


def test_revision_loop_stops_after_two_attempts(workflow, fake_llm, sent_emails):
    fake_llm.critiques = [bad_critique()]  # the Critic is never satisfied
    state, request = workflow.snapshot(workflow.start(QUESTION, RECIPIENT))
    assert request is None, "an invalid report must never be offered for approval"
    assert state["final_status"] == "validation_failed"
    assert state["critic_status"] == "FAIL" and state["revision_count"] == 2
    assert [name for name, _ in fake_llm.calls].count("SummaryOutput") == 3  # first draft + 2 revisions
    assert state["critic_issues"] and sent_emails == []


# --------------------------------------------- synthetic / live evidence separation

def test_sources_stay_separate_end_to_end(workflow, fake_llm, monkeypatch):
    live_record = StudyRecord(record_id="PMID:11111111", source_type="pubmed", pmid="11111111",
                              title="Old metformin trial", publication_year=2001, abstract="A cardiovascular metformin trial.")
    monkeypatch.setattr(search_agent, "retrieve_live", lambda q: RetrievalResult(
        source_type="pubmed", status="ok", records=[live_record]))
    state, _ = workflow.snapshot(workflow.start(QUESTION, RECIPIENT))
    assert {r["source_type"] for r in state["synthetic_results"]["records"]} == {"synthetic"}
    assert {r["source_type"] for r in state["live_results"]["records"]} == {"pubmed"}
    assert all(d["record_id"].startswith("SYN") for d in state["screening_results"]["synthetic"])
    assert [d["record_id"] for d in state["screening_results"]["pubmed"]] == ["PMID:11111111"]
    for _, prompt in fake_llm.calls:
        assert "PMID:11111111" not in prompt


def test_mislabelled_record_is_refused(workflow, monkeypatch, synthetic_records):
    monkeypatch.setattr(search_agent, "retrieve_live", lambda q: RetrievalResult(
        source_type="pubmed", status="ok", records=synthetic_records[:1]))
    with pytest.raises(ValueError, match="labelled synthetic but arrived in live_results"):
        workflow.start(QUESTION, RECIPIENT)


# ----------------------------------------------------------- interrupted workflows

def test_run_waiting_for_approval_survives_a_restart(workflow, fake_llm, sent_emails):
    run_id = workflow.start(QUESTION, RECIPIENT)
    workflow.close()

    restarted = Workflow()  # new connection, new graph object: like a new process
    try:
        _, request = restarted.snapshot(run_id)
        assert request is not None
        restarted.decide(run_id, "approve", request["version_hash"])
        state, _ = restarted.snapshot(run_id)
        assert state["final_status"] == "sent" and len(sent_emails) == 1
    finally:
        restarted.close()


def test_run_that_crashed_mid_node_resumes_from_the_checkpoint(workflow, fake_llm, monkeypatch):
    original = critic_agent.review
    ids = []

    def crash(*args, **kwargs):
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(critic_agent, "review", crash)
    import uuid
    real_uuid4 = uuid.uuid4
    def capture():
        value = real_uuid4()
        ids.append(value.hex[:12])
        return value
    monkeypatch.setattr(uuid, "uuid4", capture)
    with pytest.raises(RuntimeError, match="simulated crash"):
        workflow.start(QUESTION, RECIPIENT)

    run_id = ids[0]
    monkeypatch.setattr(critic_agent, "review", original)
    calls_before = len(fake_llm.calls)
    workflow.continue_interrupted(run_id)
    _, request = workflow.snapshot(run_id)
    assert request is not None
    # Only the Critic ran again; the Summarizer's work came from the checkpoint.
    assert [name for name, _ in fake_llm.calls[calls_before:]] == ["LLMCriticOutput"]
