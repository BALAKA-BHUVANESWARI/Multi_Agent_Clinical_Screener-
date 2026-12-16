"""The Supervisor: the only component that decides what runs next.

Every worker node does its job, records a `stage`, and hands control back here.
`route` is a pure function of the state, which makes the routing easy to test and explain.
"""

from typing import List, Union

from langgraph.graph import END

from app.config import get_settings
from app.orchestration.state import ScreenerState
from app.services.observability import log_event

MAX_DELIVERY_ATTEMPTS = 3


def route(state: ScreenerState) -> Union[str, List[str]]:
    stage = state.get("stage", "")

    if stage == "validated":
        # Returning two node names makes LangGraph run them in parallel.
        return ["pubmed_retrieval", "synthetic_retrieval"]

    if stage == "retrieved":
        both = [state["live_results"]["status"], state["synthetic_results"]["status"]]
        if all(status in ("error", "skipped") for status in both):
            return "finalize"  # nothing was retrieved because of failures: stop safely
        return "eligibility"

    if stage == "screened":
        return "summarizer"

    if stage == "summary_failed":
        return "finalize"

    if stage == "summarized":
        return "critic"

    if stage == "critiqued":
        status = state["critic_status"]
        if status == "PASS":
            return "prepare_report"
        if status == "REVISE" and state.get("revision_count", 0) < get_settings().max_critic_revisions:
            return "summarizer"
        return "finalize"  # FAIL, or revisions exhausted: never offered for approval

    if stage in ("report_ready", "approval_invalid", "delivery_failed"):
        if stage == "delivery_failed" and state.get("delivery_attempts", 0) >= MAX_DELIVERY_ATTEMPTS:
            return "finalize"
        return "human_approval"

    if stage == "recipient_changed":
        return "prepare_report"  # new hash, and a new approval is required

    if stage == "changes_requested":
        return "summarizer"      # revised text goes through the Critic again

    if stage == "approved":
        same_version = state.get("approved_version_hash") == state.get("report_version_hash")
        if state.get("approval_status") == "approved" and same_version:
            return "gmail_delivery"
        return "human_approval"

    # invalid_input, rejected, delivered, delivery_uncertain, or anything unknown
    return "finalize"


def supervisor_node(state: ScreenerState) -> dict:
    target = route(state)
    log_event("route", after=state.get("stage", ""), to=target)
    return {}


DESTINATIONS = [
    "pubmed_retrieval", "synthetic_retrieval", "eligibility", "summarizer", "critic",
    "prepare_report", "human_approval", "gmail_delivery", "finalize", END,
]
