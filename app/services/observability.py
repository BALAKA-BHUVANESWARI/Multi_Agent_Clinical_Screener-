"""Structured local tracing: one JSON object per line in traces/<run_id>.jsonl.

LangSmith tracing is separate and automatic: LangGraph sends traces to LangSmith
when LANGSMITH_TRACING=true and LANGSMITH_API_KEY are set in .env.
"""

import contextvars
import json
import os
import re
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone

from app.config import get_settings

_run_id: contextvars.ContextVar[str] = contextvars.ContextVar("run_id", default="no-run")
_lock = threading.Lock()

_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),              # Google API keys
    re.compile(r"ya29\.[0-9A-Za-z_\-.]+"),                # Google OAuth access tokens
    re.compile(r"1//[0-9A-Za-z_\-]{20,}"),                # Google OAuth refresh tokens
    re.compile(r"lsv2_[0-9A-Za-z_\-]+"),                  # LangSmith keys
    re.compile(r"(?i)(api_key|key|token)=[^&\s\"']+"),    # key=... inside URLs
]


def redact(text: str) -> str:
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    for name in ("GEMINI_API_KEY", "NCBI_API_KEY", "LANGSMITH_API_KEY"):
        secret = os.getenv(name, "")
        if len(secret) >= 8:
            text = text.replace(secret, "[REDACTED]")
    return text


def set_run_id(run_id: str) -> None:
    _run_id.set(run_id)


def log_event(event: str, **fields) -> None:
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "run_id": _run_id.get(),
        "event": event,
        **fields,
    }
    line = redact(json.dumps(record, default=str, ensure_ascii=False))
    traces_dir = get_settings().traces_dir
    traces_dir.mkdir(parents=True, exist_ok=True)
    with _lock, open(traces_dir / f"{_run_id.get()}.jsonl", "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


@contextmanager
def span(kind: str, name: str):
    """Time a block of work (an agent node or a tool call) and log how it ended."""
    start = time.perf_counter()
    try:
        yield
    except Exception as exc:
        # LangGraph pauses a node for human input by raising GraphInterrupt: that is not an error.
        status = "interrupted" if type(exc).__name__ == "GraphInterrupt" else "error"
        log_event(kind, name=name, status=status,
                  duration_ms=round((time.perf_counter() - start) * 1000),
                  error="" if status == "interrupted" else f"{type(exc).__name__}: {exc}")
        raise
    log_event(kind, name=name, status="ok", duration_ms=round((time.perf_counter() - start) * 1000))
