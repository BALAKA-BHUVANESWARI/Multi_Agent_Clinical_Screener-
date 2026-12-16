"""Bounded retry with exponential backoff, shared by PubMed and the LLM client."""

import logging
import time
from typing import Callable, TypeVar

from app.services.observability import log_event

logger = logging.getLogger(__name__)
T = TypeVar("T")


class TransientError(Exception):
    """A failure that may succeed if tried again: timeout, rate limit, 5xx, bad JSON."""


class PermanentError(Exception):
    """A failure that will not fix itself: bad credentials, invalid request. Never retried."""


def with_retries(
    operation: Callable[[], T],
    *,
    name: str,
    max_retries: int,
    backoff_base_s: float,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run `operation`. Retry only on TransientError, at most `max_retries` attempts in total."""
    for attempt in range(1, max_retries + 1):
        try:
            return operation()
        except TransientError as exc:
            log_event("retry", tool=name, attempt=attempt, max_attempts=max_retries, error=str(exc))
            if attempt == max_retries:
                raise
            sleep(backoff_base_s * 2 ** (attempt - 1))
    raise AssertionError("unreachable")
