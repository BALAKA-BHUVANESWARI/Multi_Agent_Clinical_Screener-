"""Scenarios 14-17: rejection, approval, recipient changes, duplicate and uncertain delivery."""

import ast
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.config import get_settings
from app.services import approval_service, gmail_service
from app.services.report_generator import version_hash
from tests.conftest import QUESTION, RECIPIENT


@pytest.fixture
def paused(workflow, fake_llm, fake_retrieval, sent_emails):
    """A run that has reached the human approval pause."""
    run_id = workflow.start(QUESTION, RECIPIENT)
    _, request = workflow.snapshot(run_id)
    assert request is not None
    return run_id, request


def test_nothing_is_sent_before_a_decision(paused, sent_emails):
    assert sent_emails == []


def test_rejection_sends_zero_emails(workflow, paused, sent_emails):
    run_id, request = paused
    workflow.decide(run_id, "reject", request["version_hash"])
    state, pending = workflow.snapshot(run_id)
    assert pending is None and state["final_status"] == "rejected"
    assert sent_emails == []
    assert [d["decision"] for d in approval_service.decisions_for(run_id)] == ["reject"]


def test_approval_sends_exactly_one_email_with_the_reviewed_text(workflow, paused, sent_emails):
    run_id, request = paused
    workflow.decide(run_id, "approve", request["version_hash"])
    state, _ = workflow.snapshot(run_id)
    assert state["final_status"] == "sent" and state["message_id"] == "fake-message-1"
    assert sent_emails == [{"recipient": RECIPIENT, "subject": request["subject"], "body": request["body"]}]
    decision = approval_service.decisions_for(run_id)[0]
    assert decision["version_hash"] == request["version_hash"] and decision["decided_at"]


def test_second_approval_click_cannot_send_again(workflow, paused, sent_emails):
    run_id, request = paused
    workflow.decide(run_id, "approve", request["version_hash"])
    with pytest.raises(ValueError, match="not waiting"):
        workflow.decide(run_id, "approve", request["version_hash"])
    assert len(sent_emails) == 1


def test_approval_of_a_stale_version_is_refused(workflow, paused, sent_emails):
    run_id, _ = paused
    workflow.decide(run_id, "approve", "hash-of-some-older-version")
    _, pending = workflow.snapshot(run_id)
    assert pending and "different version" in pending["message"]
    assert sent_emails == []


def test_changing_recipient_invalidates_approval(workflow, paused, sent_emails):
    run_id, request = paused
    workflow.decide(run_id, "change_recipient", request["version_hash"], recipient="other@example.com")
    _, updated = workflow.snapshot(run_id)
    assert updated["recipient"] == "other@example.com"
    assert updated["version_hash"] != request["version_hash"]

    workflow.decide(run_id, "approve", request["version_hash"])  # approval of the OLD version
    assert sent_emails == []

    workflow.decide(run_id, "approve", updated["version_hash"])
    assert [m["recipient"] for m in sent_emails] == ["other@example.com"]


def test_request_changes_revises_revalidates_and_asks_again(workflow, paused, fake_llm, sent_emails):
    run_id, request = paused
    revised = fake_llm.summaries[0].model_copy(update={
        "synthesis": "Results are mixed across the three trials [SYN001] [SYN002] [SYN008]."})
    fake_llm.summaries = [revised]
    calls_before = len(fake_llm.calls)
    workflow.decide(run_id, "request_changes", request["version_hash"], feedback="Make it shorter")
    _, updated = workflow.snapshot(run_id)
    assert updated is not None and updated["version_hash"] != request["version_hash"]
    assert "Results are mixed across the three trials" in updated["body"]
    assert [name for name, _ in fake_llm.calls[calls_before:]] == ["SummaryOutput", "LLMCriticOutput"]
    assert "Make it shorter" in fake_llm.calls[calls_before][1]
    assert sent_emails == []


def test_request_changes_needs_feedback(workflow, paused):
    run_id, request = paused
    workflow.decide(run_id, "request_changes", request["version_hash"], feedback="  ")
    _, pending = workflow.snapshot(run_id)
    assert "describe the changes" in pending["message"]


# ------------------------------------- the Gmail service enforces approval itself

def test_service_refuses_without_an_approval_record(sent_emails):
    digest = version_hash(RECIPIENT, "subject", "body")
    with pytest.raises(gmail_service.ApprovalRequired):
        gmail_service.deliver_approved_report("run1", RECIPIENT, "subject", "body", digest)
    assert sent_emails == []


@pytest.mark.parametrize("recipient,subject,body", [
    ("attacker@example.com", "subject", "body"),
    (RECIPIENT, "different subject", "body"),
    (RECIPIENT, "subject", "body with one extra word"),
])
def test_service_refuses_if_anything_changed_after_approval(sent_emails, recipient, subject, body):
    digest = version_hash(RECIPIENT, "subject", "body")
    approval_service.record_decision("run1", "approve", digest, RECIPIENT)
    with pytest.raises(gmail_service.ApprovalRequired):
        gmail_service.deliver_approved_report("run1", recipient, subject, body, digest)
    assert sent_emails == []


def test_a_later_rejection_revokes_the_approval(sent_emails):
    digest = version_hash(RECIPIENT, "subject", "body")
    approval_service.record_decision("run1", "approve", digest, RECIPIENT)
    approval_service.record_decision("run1", "reject", digest, RECIPIENT)
    with pytest.raises(gmail_service.ApprovalRequired):
        gmail_service.deliver_approved_report("run1", RECIPIENT, "subject", "body", digest)


# --------------------------------------------- duplicates, failures, uncertainty

@pytest.fixture
def approved():
    digest = version_hash(RECIPIENT, "subject", "body")
    approval_service.record_decision("run1", "approve", digest, RECIPIENT)
    return lambda: gmail_service.deliver_approved_report("run1", RECIPIENT, "subject", "body", digest)


def test_duplicate_delivery_is_prevented(approved, sent_emails):
    first, second = approved(), approved()
    assert first["status"] == second["status"] == "sent"
    assert first["delivery_id"] == second["delivery_id"]
    assert len(sent_emails) == 1


def test_uncertain_result_is_not_resent(approved, monkeypatch):
    calls = []
    def timeout(*args):
        calls.append(1)
        raise gmail_service.GmailSendUncertain("timed out")
    monkeypatch.setattr(gmail_service, "_send_via_api", timeout)
    assert approved()["status"] == "uncertain"
    assert approved()["status"] == "uncertain"
    assert len(calls) == 1


def test_crash_between_claim_and_result_becomes_uncertain(approved, sent_emails):
    approval_service.claim_delivery("run1", version_hash(RECIPIENT, "subject", "body"), RECIPIENT)
    assert approved()["status"] == "uncertain"
    assert sent_emails == []


def test_definite_failure_can_be_retried(approved, monkeypatch):
    def fail(*args):
        raise gmail_service.GmailSendFailed("bad token")
    monkeypatch.setattr(gmail_service, "_send_via_api", fail)
    assert approved()["status"] == "failed"
    monkeypatch.setattr(gmail_service, "_send_via_api", lambda *a: "msg-2")
    assert approved()["status"] == "sent"


def test_delivery_failure_returns_to_the_human(workflow, paused, monkeypatch):
    def fail(*args):
        raise gmail_service.GmailSendFailed("Gmail is not authorised yet.")
    monkeypatch.setattr(gmail_service, "_send_via_api", fail)
    run_id, request = paused
    workflow.decide(run_id, "approve", request["version_hash"])
    state, pending = workflow.snapshot(run_id)
    assert state["email_status"] == "failed"
    assert pending and "NOT sent: Gmail is not authorised yet." in pending["message"]


def test_oauth_without_a_token_is_a_definite_failure():
    with pytest.raises(gmail_service.GmailSendFailed, match="not authorised yet"):
        gmail_service._send_via_api(RECIPIENT, "subject", "body")


def test_corrupt_token_is_a_definite_failure():
    path = get_settings().gmail_token_path
    path.parent.mkdir(parents=True)
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(gmail_service.GmailSendFailed, match="token file is invalid"):
        gmail_service._send_via_api(RECIPIENT, "subject", "body")


@pytest.mark.parametrize("error,expected", [
    (400, gmail_service.GmailSendFailed), (403, gmail_service.GmailSendFailed),
    (500, gmail_service.GmailSendUncertain), (TimeoutError(), gmail_service.GmailSendUncertain),
])
def test_gmail_error_classification(monkeypatch, error, expected):
    from googleapiclient import discovery
    from googleapiclient.errors import HttpError

    if isinstance(error, int):
        error = HttpError(MagicMock(status=error, reason="x"), b"{}")
    service = MagicMock()
    request = service.users.return_value.messages.return_value.send.return_value
    request.execute.side_effect = error
    monkeypatch.setattr(gmail_service, "_load_credentials", lambda: MagicMock())
    monkeypatch.setattr(discovery, "build", lambda *a, **k: service)
    with pytest.raises(expected):
        gmail_service._send_via_api(RECIPIENT, "subject", "body")
    request.execute.assert_called_once_with(num_retries=0)


@pytest.mark.parametrize("address", ["a@b.com, c@d.com", "a@b.com\nBcc: c@d.com", "nobody", ""])
def test_unsafe_recipients_are_invalid(address):
    assert not approval_service.is_valid_email(address)


def test_agents_cannot_reach_gmail():
    """No agent module imports the Gmail service."""
    agents = Path(__file__).resolve().parents[1] / "app" / "agents"
    for path in agents.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
                assert not any("gmail" in n.lower() or "google" in n.lower() for n in names), path.name


# ------------------- approval time limit: a late approval is refused, time never approves

@pytest.fixture
def wait(monkeypatch):
    """wait(hours) moves the approval clock forward."""
    def move(hours):
        later = datetime.now(timezone.utc) + timedelta(hours=hours)
        monkeypatch.setattr(approval_service, "_utcnow", lambda: later)
    return move


def test_waiting_never_approves_or_sends_by_itself(workflow, paused, wait, sent_emails):
    run_id, _ = paused
    wait(24 * 30)
    workflow.continue_interrupted(run_id)
    state, pending = workflow.snapshot(run_id)
    assert pending is not None and state["approval_status"] == "pending"
    assert approval_service.decisions_for(run_id) == [] and sent_emails == []


def test_approval_within_the_time_limit_is_accepted(workflow, paused, wait, sent_emails):
    run_id, request = paused
    wait(23)
    workflow.decide(run_id, "approve", request["version_hash"])
    assert len(sent_emails) == 1


def test_approval_after_the_time_limit_is_refused_and_asked_again(workflow, paused, wait, sent_emails):
    run_id, request = paused
    wait(25)
    workflow.decide(run_id, "approve", request["version_hash"])
    _, pending = workflow.snapshot(run_id)
    assert sent_emails == []
    assert pending and "had expired, so nothing was sent" in pending["message"]
    assert [d["decision"] for d in approval_service.decisions_for(run_id)] == ["expired"]

    workflow.decide(run_id, "approve", pending["version_hash"])  # the fresh approval
    assert len(sent_emails) == 1


def test_renewing_restarts_the_clock_and_sends_nothing(workflow, paused, wait, sent_emails):
    run_id, request = paused
    wait(25)
    assert approval_service.is_expired(request["requested_at"])
    workflow.decide(run_id, "renew", request["version_hash"])
    _, pending = workflow.snapshot(run_id)
    assert sent_emails == []
    assert pending and not approval_service.is_expired(pending["requested_at"])


def test_an_expired_request_can_still_be_rejected(workflow, paused, wait, sent_emails):
    run_id, request = paused
    wait(25)
    workflow.decide(run_id, "reject", request["version_hash"])
    state, _ = workflow.snapshot(run_id)
    assert state["final_status"] == "rejected" and sent_emails == []


def test_a_changed_report_gets_a_new_time_window(workflow, paused, wait, sent_emails):
    run_id, request = paused
    wait(25)
    workflow.decide(run_id, "change_recipient", request["version_hash"], recipient="other@example.com")
    _, updated = workflow.snapshot(run_id)
    assert not approval_service.is_expired(updated["requested_at"])


def test_a_request_with_no_recorded_time_counts_as_expired(monkeypatch):
    assert approval_service.is_expired("")  # e.g. a run saved before the time limit existed
    monkeypatch.setenv("APPROVAL_TIMEOUT_HOURS", "0")
    assert not approval_service.is_expired("")


def test_the_time_limit_can_be_switched_off(workflow, paused, wait, sent_emails, monkeypatch):
    monkeypatch.setenv("APPROVAL_TIMEOUT_HOURS", "0")
    run_id, request = paused
    wait(1000)
    workflow.decide(run_id, "approve", request["version_hash"])
    assert len(sent_emails) == 1


def test_service_refuses_to_send_on_an_old_approval(approved, wait, sent_emails):
    wait(25)
    with pytest.raises(gmail_service.ApprovalRequired, match="has expired"):
        approved()
    assert sent_emails == []


def test_a_report_already_sent_is_still_reported_as_sent_later(approved, wait, sent_emails):
    assert approved()["status"] == "sent"
    wait(25)
    assert approved()["status"] == "sent"
    assert len(sent_emails) == 1


# ------------------------------- real delivery: only when explicitly requested

@pytest.mark.gmail
@pytest.mark.skipif(not os.getenv("GMAIL_TEST_RECIPIENT"), reason="set GMAIL_TEST_RECIPIENT to send a real email")
def test_real_gmail_delivery(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("GMAIL_TOKEN_PATH", str(root / "secrets" / "token.json"))
    recipient = os.environ["GMAIL_TEST_RECIPIENT"]
    subject, body = "[Test] Clinical screener delivery test", "Synthetic test message. Not medical evidence."
    answer = input(f"\nType APPROVE to send one real test email to {recipient}: ")
    if answer != "APPROVE":
        pytest.skip("not approved by the human")
    digest = version_hash(recipient, subject, body)
    approval_service.record_decision("gmail-test", "approve", digest, recipient)
    row = gmail_service.deliver_approved_report("gmail-test", recipient, subject, body, digest)
    assert row["status"] == "sent", row["error"]
