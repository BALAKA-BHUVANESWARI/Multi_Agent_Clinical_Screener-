"""Agent 1: Search / Retrieval.

Two independent functions, so LangGraph can run them as parallel branches.
Each returns a RetrievalResult for exactly one source. They never see each other's records.
"""

from datetime import date

from app.config import get_settings
from app.retrieval import pubmed, vector_store
from app.schemas.research import RetrievalResult
from app.services.observability import span


def retrieve_live(question: str) -> RetrievalResult:
    return pubmed.search_pubmed(question)


def retrieve_synthetic(question: str) -> RetrievalResult:
    base = dict(source_type="synthetic", query=question, search_date=date.today().isoformat())
    try:
        store = vector_store.get_store()
        with span("tool_call", "faiss.search"):
            records = store.search(question, get_settings().rag_top_k)
    except Exception as exc:
        return RetrievalResult(status="error", error=f"{type(exc).__name__}: {exc}", **base)
    return RetrievalResult(status="ok" if records else "empty", records=records, **base)
