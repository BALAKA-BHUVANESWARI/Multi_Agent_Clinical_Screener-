"""The shared state that flows through the LangGraph workflow.

Every value is plain JSON-compatible data (Pydantic models are validated by the agents and then
stored with model_dump()), so the SQLite checkpointer can save and restore it safely.
"""

from typing import Any, Dict, List, TypedDict


class ScreenerState(TypedDict, total=False):
    # Input
    thread_id: str
    research_question: str
    use_pubmed: bool

    # Retrieval: the two sources live in two different keys and are never merged
    live_results: Dict[str, Any]         # RetrievalResult for PubMed
    synthetic_results: Dict[str, Any]    # RetrievalResult for the synthetic corpus
    retrieval_errors: List[str]

    # Eligibility, keyed by source ("pubmed" / "synthetic")
    screening_results: Dict[str, List[Dict[str, Any]]]
    eligible_studies: Dict[str, List[Dict[str, Any]]]

    # Summarizer, keyed by source
    evidence_table: Dict[str, List[Dict[str, Any]]]
    synthesis: Dict[str, Dict[str, Any]]  # {"text": str, "limitations": [str]}

    # Critic
    critic_status: str
    critic_issues: List[Dict[str, Any]]
    revision_count: int

    # Report and approval
    recipient: str
    subject: str
    report_body: str
    report_version_hash: str
    approval_status: str                  # pending / approved / rejected / changes_requested
    approved_version_hash: str
    approval_timestamp: str
    approval_message: str
    approval_requested_at: str            # when the human was last asked; the time limit counts from here
    human_feedback: str
    human_revision_count: int

    # Delivery
    email_status: str                     # not_sent / sent / failed / uncertain
    delivery_id: str
    message_id: str
    delivered_at: str
    delivery_attempts: int

    # Control
    stage: str                            # what just finished; the Supervisor routes on this
    final_status: str
    errors: List[str]
