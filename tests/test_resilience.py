"""Backoff behavior: retry the transient, fail fast on the deterministic."""

from __future__ import annotations

import asyncio

import pytest

from src.convfinqa.resilience import is_retryable, with_backoff

# Tiny delays keep the suite fast; jitter draws from uniform(0, cap).
FAST = {"base_delay_s": 0.001, "max_delay_s": 0.002}


def rate_limit_error():
    from pydantic_ai.exceptions import ModelHTTPError

    return ModelHTTPError(status_code=429, model_name="m", body=None)


class Flaky:
    """Fails n times with the given exception, then succeeds."""

    def __init__(self, failures: int, exc_factory) -> None:
        self.remaining = failures
        self.exc_factory = exc_factory
        self.calls = 0

    async def __call__(self) -> str:
        self.calls += 1
        if self.remaining > 0:
            self.remaining -= 1
            raise self.exc_factory()
        return "ok"


class TestIsRetryable:
    def test_429_is_retryable(self) -> None:
        assert is_retryable(rate_limit_error())

    def test_500_is_retryable(self) -> None:
        from pydantic_ai.exceptions import ModelHTTPError

        assert is_retryable(ModelHTTPError(status_code=503, model_name="m", body=None))

    def test_client_errors_are_not(self) -> None:
        from pydantic_ai.exceptions import ModelHTTPError

        assert not is_retryable(ModelHTTPError(status_code=401, model_name="m", body=None))
        assert not is_retryable(ModelHTTPError(status_code=400, model_name="m", body=None))

    def test_model_behavior_and_value_errors_are_not(self) -> None:
        assert not is_retryable(ValueError("bad schema"))

    def test_connection_error_is_retryable(self) -> None:
        assert is_retryable(ConnectionError("reset"))

    def test_model_behavior_failures_expected_but_not_retryable(self) -> None:
        # Validation exhaustion / usage limits: catch, record, never retry.
        from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded

        from src.convfinqa.resilience import EXPECTED_FAILURES

        exc = UnexpectedModelBehavior("output validation exhausted")
        assert isinstance(exc, EXPECTED_FAILURES)
        assert not is_retryable(exc)
        limit = UsageLimitExceeded("request_limit of 12 exceeded")
        assert isinstance(limit, EXPECTED_FAILURES)
        assert not is_retryable(limit)


class TestWithBackoff:
    def test_recovers_after_transient_failures(self) -> None:
        fn = Flaky(2, rate_limit_error)
        result = asyncio.run(with_backoff(fn, max_attempts=5, **FAST))
        assert result == "ok"
        assert fn.calls == 3

    def test_exhaustion_raises_original_error(self) -> None:
        from pydantic_ai.exceptions import ModelHTTPError

        fn = Flaky(10, rate_limit_error)
        with pytest.raises(ModelHTTPError):
            asyncio.run(with_backoff(fn, max_attempts=3, **FAST))
        assert fn.calls == 3  # exactly max_attempts, no more

    def test_non_retryable_fails_fast(self) -> None:
        fn = Flaky(10, lambda: ValueError("deterministic"))
        with pytest.raises(ValueError):
            asyncio.run(with_backoff(fn, max_attempts=5, **FAST))
        assert fn.calls == 1  # no pointless retries

    def test_success_needs_no_retry(self) -> None:
        fn = Flaky(0, rate_limit_error)
        assert asyncio.run(with_backoff(fn, max_attempts=5, **FAST)) == "ok"
        assert fn.calls == 1
