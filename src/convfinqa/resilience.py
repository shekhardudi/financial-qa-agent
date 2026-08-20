"""Retry with exponential backoff + full jitter for transient provider failures.

The provider SDK already retries individual HTTP requests; this layer retries
the whole turn when those retries are exhausted (bursty 429s under eval
concurrency, transient 5xx, timeouts). Retrying a turn is safe because a
failed ask() leaves the conversation state untouched.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

import httpx
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior, UsageLimitExceeded

from src.convfinqa.observability.logging import get_logger

T = TypeVar("T")
logger = get_logger(__name__)

# 408 timeout, 429 rate limit, 5xx transient, 529 provider overloaded.
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504, 529}

# The known ways an agent turn can fail operationally. Callers catch THESE
# explicitly; anything outside this tuple is a bug in our code and should
# surface loudly (traceback in the CLI, 'harness' category in eval).
EXPECTED_FAILURES: tuple[type[BaseException], ...] = (
    ModelHTTPError,  # provider HTTP errors (429/5xx retryable; 4xx not)
    UnexpectedModelBehavior,  # output validation retries exhausted, malformed responses
    UsageLimitExceeded,  # request_limit hit — the turn's tool loop didn't converge
    httpx.HTTPError,  # transport-level failures (timeouts, connection resets)
    ConnectionError,
    asyncio.TimeoutError,
)


def is_retryable(exc: BaseException) -> bool:
    """True for failures where waiting and retrying can help.

    Rate limits, overload, transient HTTP and transport errors: yes.
    Auth errors, bad requests, model-behavior failures: no — those are
    deterministic, and retrying them only burns budget.
    """
    if isinstance(exc, ModelHTTPError):
        return exc.status_code in RETRYABLE_STATUS
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    return isinstance(exc, (asyncio.TimeoutError, ConnectionError))


async def with_backoff(
    fn: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = 5,
    base_delay_s: float = 2.0,
    max_delay_s: float = 60.0,
    context: str = "",
) -> T:
    """Run ``fn``, retrying retryable failures with exponential backoff.

    Full jitter (delay ~ uniform(0, min(cap, base * 2^attempt))) keeps
    concurrent workers from re-colliding on the same rate limit.
    Non-retryable exceptions propagate immediately; retryable ones propagate
    once attempts are exhausted.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return await fn()
        except Exception as exc:
            # Broad on purpose: this is a filter, not a swallow — anything
            # non-retryable is re-raised immediately by the next line.
            if not is_retryable(exc) or attempt == max_attempts:
                raise
            cap = min(max_delay_s, base_delay_s * (2 ** (attempt - 1)))
            delay = random.uniform(0, cap)
            logger.warning(
                "retryable failure (%s: %s) attempt %d/%d — backing off %.1fs%s",
                type(exc).__name__, exc, attempt, max_attempts, delay,
                f" [{context}]" if context else "",
            )
            await asyncio.sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover
