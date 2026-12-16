"""All configuration in one place. Values come from the environment / .env file."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def _path(env_name: str, default: str) -> Path:
    """Read a path setting. Relative paths are resolved against the project root."""
    path = Path(os.getenv(env_name, default))
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    # LLM
    llm_provider: str          # "gemini" or "offline" (no LLM, extractive output)
    gemini_api_key: str
    gemini_model: str
    gemini_fallback_models: tuple  # tried in turn when gemini_model is busy or times out
    llm_timeout_s: float
    input_usd_per_1m: float        # only used to estimate cost on the Metrics page; 0 = free tier
    output_usd_per_1m: float
    # PubMed
    ncbi_api_key: str
    pubmed_timeout_s: float
    pubmed_max_results: int
    recent_years: int
    pubmed_cache_hours: float  # how long a successful search is reused; 0 switches this off
    # RAG
    embedding_model: str
    rag_top_k: int
    dataset_path: Path
    # Reliability
    max_retries: int
    backoff_base_s: float
    max_critic_revisions: int
    max_human_revisions: int
    approval_timeout_hours: float  # an approval request older than this must be renewed; 0 switches this off
    # Persistence and logs
    runtime_dir: Path
    traces_dir: Path
    # Gmail
    gmail_credentials_path: Path
    gmail_token_path: Path
    gmail_timeout_s: float
    default_recipient: str


def get_settings() -> Settings:
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        gemini_fallback_models=tuple(
            name.strip() for name in
            os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-3.6-flash").split(",")
            if name.strip()
        ),
        llm_timeout_s=float(os.getenv("LLM_TIMEOUT_S", "60")),
        input_usd_per_1m=float(os.getenv("GEMINI_INPUT_USD_PER_1M", "0")),
        output_usd_per_1m=float(os.getenv("GEMINI_OUTPUT_USD_PER_1M", "0")),
        ncbi_api_key=os.getenv("NCBI_API_KEY", "").strip(),
        pubmed_timeout_s=float(os.getenv("PUBMED_TIMEOUT_S", "20")),
        pubmed_max_results=int(os.getenv("PUBMED_MAX_RESULTS", "10")),
        recent_years=int(os.getenv("RECENT_YEARS", "5")),
        pubmed_cache_hours=float(os.getenv("PUBMED_CACHE_HOURS", "24")),
        embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        rag_top_k=int(os.getenv("RAG_TOP_K", "8")),
        dataset_path=_path("DATASET_PATH", "data/synthetic_clinical_abstracts.json"),
        max_retries=int(os.getenv("MAX_RETRIES", "3")),
        backoff_base_s=float(os.getenv("BACKOFF_BASE_S", "1.0")),
        max_critic_revisions=int(os.getenv("MAX_CRITIC_REVISIONS", "2")),
        max_human_revisions=int(os.getenv("MAX_HUMAN_REVISIONS", "3")),
        approval_timeout_hours=float(os.getenv("APPROVAL_TIMEOUT_HOURS", "24")),
        runtime_dir=_path("RUNTIME_DIR", "data/runtime"),
        traces_dir=_path("TRACES_DIR", "traces"),
        gmail_credentials_path=_path("GMAIL_CREDENTIALS_PATH", "secrets/credentials.json"),
        gmail_token_path=_path("GMAIL_TOKEN_PATH", "secrets/token.json"),
        gmail_timeout_s=float(os.getenv("GMAIL_TIMEOUT_S", "30")),
        default_recipient=os.getenv("DEFAULT_RECIPIENT", "").strip(),
    )
