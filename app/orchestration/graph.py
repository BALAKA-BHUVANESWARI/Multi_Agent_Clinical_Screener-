"""The LangGraph workflow: node functions plus the graph wiring.

Shape: hub and spoke. Every node reports back to the Supervisor, which picks the next node.
The only exception is the parallel retrieval pair, which joins at `normalize_evidence` first.
"""

from functools import wraps

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from app.agents import critic_agent, eligibility_agent, search_agent, summarizer_agent
from app.config import get_settings
from app.orchestration import supervisor
from app.orchestration.state import ScreenerState
from app.schemas.evidence import CriticResult
from app.schemas.research import ResearchQuestion, RetrievalResult, StudyRecord
from app.services import approval_service, gmail_service, report_generator
from app.services.llm import LLMError, LLMOutputError
from app.services.observability import log_event, set_run_id, span


def traced(function):
    """Give every node a timed span in the local trace file."""
    @wraps(function)
    def wrapper(state: ScreenerState):
        set_run_id(state.get("thread_id", "no-run"))
        with span("node", function.__name__):
            return function(state)
    return wrapper


@traced
def input_validation(state: ScreenerState) -> dict:
    settings = get_settings()
    log_event("run_config", provider=settings.llm_provider, model=settings.gemini_model,
              fallback_models=list(settings.gemini_fallback_models))
    try:
        question = ResearchQuestion(text=state.get("research_question", "")).text
    except ValidationError as exc:
        message = exc.errors()[0]["msg"].removeprefix("Value error, ")
        return {"stage": "invalid_input", "errors": [message]}
    recipient = state.get("recipient", "")
    if not approval_service.is_valid_email(recipient):
        return {"stage": "invalid_input", "errors": [f"'{recipient}' is not a valid recipient email address."]}
    return {"research_question": question, "stage": "validated", "errors": [],
            "revision_count": 0, "human_revision_count": 0, "delivery_attempts": 0,
            "approval_status": "pending", "email_status": "not_sent"}


@traced
def pubmed_retrieval(state: ScreenerState) -> dict:
    if not state.get("use_pubmed", True):
        return {"live_results": RetrievalResult(source_type="pubmed", status="skipped").model_dump()}
    return {"live_results": search_agent.retrieve_live(state["research_question"]).model_dump()}


@traced
def synthetic_retrieval(state: ScreenerState) -> dict:
    return {"synthetic_results": search_agent.retrieve_synthetic(state["research_question"]).model_dump()}


@traced
def normalize_evidence(state: ScreenerState) -> dict:
    """Join point of the two branches. Validates both results and collects their errors."""
    problems = []
    for key, expected in (("live_results", "pubmed"), ("synthetic_results", "synthetic")):
        result = RetrievalResult.model_validate(state[key])
        for record in result.records:
            if record.source_type != expected:
                raise ValueError(f"{record.record_id} is labelled {record.source_type} but arrived in {key}")
        if result.status == "error":
            problems.append(f"{expected} retrieval failed: {result.error}")
    return {"retrieval_errors": problems, "errors": state.get("errors", []) + problems, "stage": "retrieved"}


def _records_by_source(state: ScreenerState) -> dict:
    return {
        "synthetic": [StudyRecord(**r) for r in state["synthetic_results"]["records"]],
        "pubmed": [StudyRecord(**r) for r in state["live_results"]["records"]],
    }


@traced
def eligibility(state: ScreenerState) -> dict:
    screening, eligible, errors = {}, {}, list(state.get("errors", []))
    for source, records in _records_by_source(state).items():
        decisions, problems = eligibility_agent.screen(records)
        errors += problems
        screening[source] = [d.model_dump() for d in decisions]
        included = {d.record_id for d in decisions if d.decision == "INCLUDE"}
        eligible[source] = [r.model_dump() for r in records if r.record_id in included]
    return {"screening_results": screening, "eligible_studies": eligible, "errors": errors, "stage": "screened"}


FALLBACK_WARNING = "Gemini's summary of the"


@traced
def summarizer(state: ScreenerState) -> dict:
    stage = state["stage"]
    is_critic_revision = stage == "critiqued"
    feedback = state.get("human_feedback", "")
    table, synthesis, warnings = {}, {}, []
    for source, eligible in state["eligible_studies"].items():
        records = [StudyRecord(**r) for r in eligible]  # INCLUDED studies only
        sizes = {d["record_id"]: d["sample_size"] for d in state["screening_results"][source]}
        issues = previous = None
        if is_critic_revision:
            issues = [i for i in state["critic_issues"] if i["source_type"] == source]
        if is_critic_revision or feedback:
            previous = {"studies": state["evidence_table"].get(source, []), **state["synthesis"].get(source, {})}
        extractive = False
        try:
            rows, text, limitations = summarizer_agent.summarize(records, sizes, issues, feedback, previous,
                                                               question=state["research_question"])
        except LLMOutputError as exc:
            log_event("offline_fallback", source=source, error=str(exc))
            rows, text, limitations = summarizer_agent.summarize_without_llm(records, sizes)
            extractive = True
            warnings.append(f"{FALLBACK_WARNING} {source} source failed validation, "
                            "so that section quotes the abstracts directly.")
        except LLMError as exc:
            return {"stage": "summary_failed",
                    "errors": state.get("errors", []) + [f"Summarizer failed for the {source} source: {exc}"]}
        table[source] = [row.model_dump() for row in rows]
        synthesis[source] = {"text": text, "limitations": limitations}
        if extractive:
            synthesis[source]["extractive"] = True
    update = {"evidence_table": table, "synthesis": synthesis, "stage": "summarized"}
    # Fallback warnings describe the current draft only: a later valid summary clears them.
    known = state.get("errors", [])
    errors = [e for e in known if not e.startswith(FALLBACK_WARNING)] + warnings
    if errors != known:
        update["errors"] = errors
    if is_critic_revision:
        update["revision_count"] = state.get("revision_count", 0) + 1
    return update


@traced
def critic(state: ScreenerState) -> dict:
    drafts = {}
    for source, rows in state["evidence_table"].items():
        summary = state["synthesis"][source]
        drafts[source] = {"rows": rows, "synthesis": summary["text"], "limitations": summary["limitations"]}
        if summary.get("extractive"):
            drafts[source]["extractive"] = True
    result = critic_agent.review(drafts, _records_by_source(state), state["screening_results"],
                                 state.get("revision_count", 0), get_settings().max_critic_revisions)
    result = CriticResult.model_validate(result.model_dump())
    log_event("critic_decision", status=result.status, revision_count=result.revision_count,
              issues=len(result.issues))
    return {"critic_status": result.status, "critic_issues": [i.model_dump() for i in result.issues],
            "stage": "critiqued"}


@traced
def prepare_report(state: ScreenerState) -> dict:
    subject = report_generator.build_subject(state["research_question"])
    body = report_generator.build_report(state)
    return {"subject": subject, "report_body": body,
            "report_version_hash": report_generator.version_hash(state["recipient"], subject, body),
            "approval_status": "pending", "approved_version_hash": "", "human_feedback": "",
            "approval_requested_at": approval_service.now(), "stage": "report_ready"}


@traced
def human_approval(state: ScreenerState) -> dict:
    # interrupt() saves the state and stops here. When the human answers, LangGraph re-runs this
    # node from the top and interrupt() returns their answer. Nothing above it has side effects.
    answer = interrupt({
        "recipient": state["recipient"], "subject": state["subject"], "body": state["report_body"],
        "version_hash": state["report_version_hash"], "critic_status": state["critic_status"],
        "message": state.get("approval_message", ""), "requested_at": state.get("approval_requested_at", ""),
    })
    if not isinstance(answer, dict):
        return {"stage": "approval_invalid", "approval_message": "The response was not understood."}

    action = answer.get("action")
    thread_id, current = state["thread_id"], state["report_version_hash"]
    recipient = state["recipient"]

    if answer.get("version_hash") != current:
        return {"stage": "approval_invalid",
                "approval_message": "That decision referred to a different version of the report. Please review this one."}

    if action == "approve":
        # Time never approves anything. A late "approve" is refused and the human is asked again.
        if approval_service.is_expired(state.get("approval_requested_at", "")):
            approval_service.record_decision(thread_id, "expired", current, recipient)
            log_event("approval_decision", decision="expired", version_hash=current)
            return {"stage": "approval_invalid", "approval_requested_at": approval_service.now(),
                    "approval_message": "This approval request had expired, so nothing was sent. "
                                        "Please read the report again and approve it if it is still right."}
        timestamp = approval_service.record_decision(thread_id, "approve", current, recipient)
        log_event("approval_decision", decision="approve", version_hash=current)
        return {"stage": "approved", "approval_status": "approved", "approved_version_hash": current,
                "approval_timestamp": timestamp, "approval_message": ""}

    if action == "renew":
        approval_service.record_decision(thread_id, "renew", current, recipient)
        log_event("approval_decision", decision="renew", version_hash=current)
        return {"stage": "approval_invalid", "approval_requested_at": approval_service.now(),
                "approval_message": "The approval request was renewed. Nothing has been sent. "
                                    "Please read the report again and approve it if it is still right."}

    if action == "reject":
        timestamp = approval_service.record_decision(thread_id, "reject", current, recipient, answer.get("feedback", ""))
        log_event("approval_decision", decision="reject", version_hash=current)
        return {"stage": "rejected", "approval_status": "rejected", "approved_version_hash": "",
                "approval_timestamp": timestamp, "approval_message": ""}

    if action == "request_changes":
        feedback = (answer.get("feedback") or "").strip()
        if not feedback:
            return {"stage": "approval_invalid", "approval_message": "Please describe the changes you want."}
        used = state.get("human_revision_count", 0)
        if used >= get_settings().max_human_revisions:
            return {"stage": "approval_invalid",
                    "approval_message": f"The limit of {used} requested revisions is reached. Approve or reject this version."}
        approval_service.record_decision(thread_id, "request_changes", current, recipient, feedback)
        log_event("approval_decision", decision="request_changes", version_hash=current)
        return {"stage": "changes_requested", "approval_status": "changes_requested", "approved_version_hash": "",
                "human_feedback": feedback, "human_revision_count": used + 1, "revision_count": 0, "approval_message": ""}

    if action == "change_recipient":
        new_recipient = (answer.get("recipient") or "").strip()
        if not approval_service.is_valid_email(new_recipient):
            return {"stage": "approval_invalid", "approval_message": f"'{new_recipient}' is not a valid email address."}
        approval_service.record_decision(thread_id, "change_recipient", current, new_recipient)
        log_event("approval_decision", decision="change_recipient", version_hash=current)
        return {"stage": "recipient_changed", "recipient": new_recipient, "approval_status": "pending",
                "approved_version_hash": "",
                "approval_message": "The recipient changed, so any earlier approval no longer applies. Please review again."}

    return {"stage": "approval_invalid", "approval_message": f"Unknown action: {action!r}"}


@traced
def gmail_delivery(state: ScreenerState) -> dict:
    attempts = state.get("delivery_attempts", 0) + 1
    try:
        row = gmail_service.deliver_approved_report(state["thread_id"], state["recipient"], state["subject"],
                                                    state["report_body"], state.get("approved_version_hash", ""))
    except gmail_service.ApprovalRequired as exc:
        return {"stage": "approval_invalid", "approval_message": str(exc), "approved_version_hash": "",
                "approval_requested_at": approval_service.now()}

    log_event("delivery", status=row["status"], delivery_id=row["delivery_id"])
    update = {"delivery_id": row["delivery_id"], "email_status": row["status"], "message_id": row["message_id"],
              "delivered_at": row["updated_at"], "delivery_attempts": attempts}
    if row["status"] == "sent":
        return {**update, "stage": "delivered"}
    if row["status"] == "failed":
        return {**update, "stage": "delivery_failed", "approved_version_hash": "",
                "approval_requested_at": approval_service.now(),
                "approval_message": f"The email was NOT sent: {row['error']} Fix the problem and approve again to retry, or reject."}
    return {**update, "stage": "delivery_uncertain",
            "errors": state.get("errors", []) + [f"Delivery result is uncertain: {row['error']}"]}


@traced
def finalize(state: ScreenerState) -> dict:
    stage = state.get("stage", "")
    if stage == "invalid_input":
        status = "invalid_input"
    elif stage == "rejected":
        status = "rejected"
    elif stage == "delivered":
        status = "sent"
    elif stage == "delivery_uncertain":
        status = "delivery_uncertain"
    elif stage == "delivery_failed":
        status = "delivery_failed"
    elif stage == "retrieved":
        status = "retrieval_failed"
    elif stage == "summary_failed":
        status = "summary_failed"
    elif stage == "critiqued":
        status = "validation_failed"
    else:
        status = "stopped"
    log_event("run_finished", final_status=status)
    return {"final_status": status}


def build_graph(checkpointer):
    graph = StateGraph(ScreenerState)

    nodes = [input_validation, pubmed_retrieval, synthetic_retrieval, normalize_evidence, eligibility,
             summarizer, critic, prepare_report, human_approval, gmail_delivery, finalize]
    for node in nodes:
        graph.add_node(node.__name__, node)
    graph.add_node("supervisor", supervisor.supervisor_node)

    graph.add_edge(START, "input_validation")
    graph.add_edge("input_validation", "supervisor")
    graph.add_conditional_edges("supervisor", supervisor.route, supervisor.DESTINATIONS)

    # Parallel branches: normalize_evidence waits until BOTH retrievals have finished.
    graph.add_edge(["pubmed_retrieval", "synthetic_retrieval"], "normalize_evidence")

    for name in ["normalize_evidence", "eligibility", "summarizer", "critic",
                 "prepare_report", "human_approval", "gmail_delivery"]:
        graph.add_edge(name, "supervisor")
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer)
