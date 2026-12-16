"""Shared fixtures. No unit test touches the real Gemini, PubMed or Gmail services."""

import json
from pathlib import Path

import pytest

from app.retrieval import pubmed
from app.retrieval.ingestion import load_synthetic_records
from app.schemas.evidence import LLMCriticOutput, StudyExtraction, SummaryOutput
from app.schemas.research import RetrievalResult, StudyRecord
from app.services import gmail_service, llm

DATASET = Path(__file__).resolve().parents[1] / "data" / "synthetic_clinical_abstracts.json"


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch, tmp_path):
    """Every test gets its own databases, traces folder and a fake API key."""
    monkeypatch.setenv("RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("TRACES_DIR", str(tmp_path / "traces"))
    monkeypatch.setenv("GMAIL_TOKEN_PATH", str(tmp_path / "secrets" / "token.json"))
    monkeypatch.setenv("GMAIL_CREDENTIALS_PATH", str(tmp_path / "secrets" / "credentials.json"))
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("BACKOFF_BASE_S", "0")
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "")  # tests of the fallback set their own
    monkeypatch.setenv("NCBI_API_KEY", "")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")


@pytest.fixture
def synthetic_records():
    return load_synthetic_records(DATASET)


@pytest.fixture
def by_id(synthetic_records):
    return {r.record_id: r for r in synthetic_records}


def extraction(record_id, n, events, follow_up):
    return StudyExtraction(
        record_id=record_id, study_design="Randomised placebo-controlled trial", sample_size=str(n),
        population="Adults with type 2 diabetes", treatment="Metformin", comparator="Placebo",
        primary_outcome="Cardiovascular events", follow_up=follow_up, event_counts=events,
    )


def good_summary() -> SummaryOutput:
    return SummaryOutput(
        studies=[
            extraction("SYN001", 240, "Metformin: 12/120; Placebo: 20/120", "18 months"),
            extraction("SYN002", 320, "Metformin: 24/160; Placebo: 16/160", "18 months"),
            extraction("SYN008", 160, "Metformin: 6/80; Placebo: 7/80", "12 months"),
        ],
        synthesis=(
            "The findings are mixed. Fewer events occurred with metformin in one trial (12 versus 20) [SYN001]. "
            "More events occurred with metformin in another (24 versus 16) [SYN002]. "
            "The third trial had similar numbers at 12 months (6 versus 7) [SYN008]. "
            "These results do not show a proven benefit."
        ),
        limitations=["No confidence intervals or p-values are reported."],
    )


@pytest.fixture
def fake_llm(monkeypatch):
    """Replaces the LLM. Tests can change `summaries` and `critiques` to script its answers."""

    class FakeLLM:
        def __init__(self):
            self.summaries = [good_summary()]
            self.critiques = [LLMCriticOutput(issues=[])]
            self.calls = []

        def __call__(self, system, user, schema):
            self.calls.append((schema.__name__, user))
            queue = {"SummaryOutput": self.summaries, "LLMCriticOutput": self.critiques}[schema.__name__]
            answer = queue.pop(0) if len(queue) > 1 else queue[0]
            if isinstance(answer, Exception):
                raise answer
            return answer

    fake = FakeLLM()
    monkeypatch.setattr(llm, "generate_structured", fake)
    return fake


@pytest.fixture
def fake_retrieval(monkeypatch, synthetic_records):
    """Synthetic branch returns all eight fixtures; PubMed branch returns 'empty'."""
    from app.agents import search_agent

    monkeypatch.setattr(search_agent, "retrieve_synthetic", lambda q: RetrievalResult(
        source_type="synthetic", status="ok", records=synthetic_records, query=q, search_date="2026-12-16"))
    monkeypatch.setattr(search_agent, "retrieve_live", lambda q: RetrievalResult(
        source_type="pubmed", status="empty", query="test query", search_date="2026-12-16"))


@pytest.fixture
def sent_emails(monkeypatch):
    """Replaces the single network call to Gmail and records what would have been sent."""
    outbox = []

    def fake_send(recipient, subject, body):
        outbox.append({"recipient": recipient, "subject": subject, "body": body})
        return f"fake-message-{len(outbox)}"

    monkeypatch.setattr(gmail_service, "_send_via_api", fake_send)
    return outbox


@pytest.fixture
def workflow():
    from app.orchestration.runner import Workflow

    wf = Workflow()
    yield wf
    wf.close()


QUESTION = "What do the eligible synthetic trials report about metformin and cardiovascular outcomes?"
RECIPIENT = "reviewer@example.com"
