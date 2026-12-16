"""Persistent audit records: human approval decisions and email delivery attempts (SQLite)."""

import re
import sqlite3
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple

from app.config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS approvals (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id     TEXT NOT NULL,
    decision      TEXT NOT NULL,
    version_hash  TEXT NOT NULL,
    recipient     TEXT NOT NULL,
    feedback      TEXT NOT NULL DEFAULT '',
    decided_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS deliveries (
    delivery_id   TEXT PRIMARY KEY,
    thread_id     TEXT NOT NULL,
    version_hash  TEXT NOT NULL,
    recipient     TEXT NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('sending', 'sent', 'failed', 'uncertain')),
    message_id    TEXT NOT NULL DEFAULT '',
    error         TEXT NOT NULL DEFAULT '',
    updated_at    TEXT NOT NULL,
    UNIQUE (thread_id, version_hash)
);
"""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def now() -> str:
    return _utcnow().isoformat(timespec="seconds")


def expires_at(timestamp: str) -> Optional[datetime]:
    """When a request or approval made at `timestamp` expires. None if there is no time limit."""
    hours = get_settings().approval_timeout_hours
    if hours <= 0 or not timestamp:
        return None
    return datetime.fromisoformat(timestamp) + timedelta(hours=hours)


def is_expired(timestamp: str) -> bool:
    """A missing time counts as expired: if we do not know how old a request is, the human is asked again."""
    if get_settings().approval_timeout_hours <= 0:
        return False
    deadline = expires_at(timestamp)
    return deadline is None or _utcnow() > deadline


def is_valid_email(address: str) -> bool:
    # One plain address only. Commas and line breaks are rejected (extra recipients / header injection).
    return bool(re.fullmatch(r"[^@\s,;<>\"]+@[^@\s,;<>\"]+\.[^@\s,;<>\"]+", address or ""))


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    runtime = get_settings().runtime_dir
    runtime.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(runtime / "audit.sqlite", timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        connection.executescript(SCHEMA)
        with connection:  # commits on success, rolls back on error
            yield connection
    finally:
        connection.close()


def record_decision(thread_id: str, decision: str, version_hash: str, recipient: str, feedback: str = "") -> str:
    timestamp = now()
    with connect() as db:
        db.execute(
            "INSERT INTO approvals (thread_id, decision, version_hash, recipient, feedback, decided_at) VALUES (?,?,?,?,?,?)",
            (thread_id, decision, version_hash, recipient, feedback, timestamp),
        )
    return timestamp


def is_approved(thread_id: str, version_hash: str) -> bool:
    """True only if the MOST RECENT human decision for this run is an approval of this exact version."""
    with connect() as db:
        row = db.execute(
            "SELECT decision, version_hash FROM approvals WHERE thread_id = ? ORDER BY id DESC LIMIT 1", (thread_id,)
        ).fetchone()
    return bool(row) and row["decision"] == "approve" and row["version_hash"] == version_hash


def approval_is_stale(thread_id: str) -> bool:
    """True if the most recent human decision for this run is older than the time limit."""
    with connect() as db:
        row = db.execute(
            "SELECT decided_at FROM approvals WHERE thread_id = ? ORDER BY id DESC LIMIT 1", (thread_id,)
        ).fetchone()
    return bool(row) and is_expired(row["decided_at"])


def find_delivery(thread_id: str, version_hash: str) -> Optional[dict]:
    with connect() as db:
        row = db.execute("SELECT * FROM deliveries WHERE thread_id = ? AND version_hash = ?",
                         (thread_id, version_hash)).fetchone()
    return dict(row) if row else None


def decisions_for(thread_id: str) -> List[dict]:
    with connect() as db:
        rows = db.execute("SELECT * FROM approvals WHERE thread_id = ? ORDER BY id", (thread_id,)).fetchall()
    return [dict(row) for row in rows]


def outcome_counts(thread_ids: Iterable[str]) -> Tuple[Dict[str, int], Dict[str, int]]:
    """(human decisions by type, email deliveries by status) for the given runs."""
    wanted = set(thread_ids)
    with connect() as db:
        decisions = Counter(row["decision"] for row in db.execute("SELECT thread_id, decision FROM approvals")
                            if row["thread_id"] in wanted)
        deliveries = Counter(row["status"] for row in db.execute("SELECT thread_id, status FROM deliveries")
                             if row["thread_id"] in wanted)
    return dict(decisions), dict(deliveries)


def decisions_by_run(thread_ids: Iterable[str]) -> Dict[str, Set[str]]:
    """The kinds of decision recorded for each of the given runs that has any."""
    wanted = set(thread_ids)
    found: Dict[str, Set[str]] = {}
    with connect() as db:
        for row in db.execute("SELECT thread_id, decision FROM approvals"):
            if row["thread_id"] in wanted:
                found.setdefault(row["thread_id"], set()).add(row["decision"])
    return found


def claim_delivery(thread_id: str, version_hash: str, recipient: str) -> Tuple[bool, dict]:
    """Atomically reserve the right to send this approved version.

    Returns (may_send, delivery_row). Only a brand-new row, or one whose previous attempt
    definitely failed, may be sent. 'sent', 'sending' and 'uncertain' are never re-sent.
    """
    with connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT * FROM deliveries WHERE thread_id = ? AND version_hash = ?",
                         (thread_id, version_hash)).fetchone()
        if row is None:
            delivery_id = str(uuid.uuid4())
            db.execute(
                "INSERT INTO deliveries (delivery_id, thread_id, version_hash, recipient, status, updated_at) VALUES (?,?,?,?,'sending',?)",
                (delivery_id, thread_id, version_hash, recipient, now()),
            )
        elif row["status"] == "failed":
            delivery_id = row["delivery_id"]
            db.execute("UPDATE deliveries SET status = 'sending', error = '', updated_at = ? WHERE delivery_id = ?",
                       (now(), delivery_id))
        else:
            return False, dict(row)
        fresh = db.execute("SELECT * FROM deliveries WHERE delivery_id = ?", (delivery_id,)).fetchone()
    return True, dict(fresh)


def finish_delivery(delivery_id: str, status: str, message_id: str = "", error: str = "") -> dict:
    with connect() as db:
        db.execute("UPDATE deliveries SET status = ?, message_id = ?, error = ?, updated_at = ? WHERE delivery_id = ?",
                   (status, message_id, error, now(), delivery_id))
        row = db.execute("SELECT * FROM deliveries WHERE delivery_id = ?", (delivery_id,)).fetchone()
    return dict(row)


def get_delivery(delivery_id: str) -> Optional[dict]:
    with connect() as db:
        row = db.execute("SELECT * FROM deliveries WHERE delivery_id = ?", (delivery_id,)).fetchone()
    return dict(row) if row else None
