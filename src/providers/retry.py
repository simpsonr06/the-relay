"""Explicit, observable retry strategy with bounded exponential backoff and jitter."""

from __future__ import annotations

import logging
import random
import re
from typing import Optional

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    InternalServerError,
    RateLimitError,
)

logger = logging.getLogger(__name__)


def sanitize_error_message(msg: str) -> str:
    """Ensure no API keys or authorization bearer tokens are logged or raised."""
    sanitized = re.sub(r"gsk_[A-Za-z0-9_\-]+", "gsk_***", msg)
    sanitized = re.sub(r"Bearer\s+[A-Za-z0-9_\-\.]+", "Bearer ***", sanitized, flags=re.IGNORECASE)
    return sanitized


def parse_retry_after(error: Exception) -> Optional[float]:
    """Extract Retry-After header from an HTTP exception if available."""
    response = getattr(error, "response", None)
    if response is not None and hasattr(response, "headers"):
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                return max(0.1, float(retry_after))
            except ValueError:
                pass

    # Extract delay from error message body or string e.g. "Please try again in 19.485s"
    err_str = str(error)
    match = re.search(r"try again in ([0-9]+(?:\.[0-9]+)?)s", err_str, re.IGNORECASE)
    if match:
        try:
            return max(0.1, float(match.group(1)) + 0.5)
        except ValueError:
            pass

    return None


def calculate_backoff_delay(
    attempt: int,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    backoff_factor: float = 2.0,
    jitter: bool = True,
) -> float:
    """Compute bounded exponential backoff delay with full jitter.

    Formula:
        raw_delay = min(max_delay, base_delay * (backoff_factor ** attempt))
        actual_delay = uniform(0.1, raw_delay) if jitter else raw_delay
    """
    raw_delay = min(max_delay, base_delay * (backoff_factor ** attempt))
    if jitter:
        # Full jitter: random duration between 0.1 and raw_delay
        return random.uniform(0.1, raw_delay)
    return raw_delay


class RetryPolicy:
    """Configurable retry policy for external LLM inference requests."""

    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 0.5,
        max_delay: float = 8.0,
        backoff_factor: float = 2.0,
        jitter: bool = True,
    ) -> None:
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.backoff_factor = backoff_factor
        self.jitter = jitter

    def is_retryable(self, error: Exception) -> bool:
        """Classify whether an exception should trigger a retry attempt.

        Non-retryable:
            - AuthenticationError (HTTP 401/403)
            - BadRequestError (HTTP 400)
            - ValueError / ConfigurationError

        Retryable:
            - RateLimitError (HTTP 429)
            - APITimeoutError
            - APIConnectionError
            - InternalServerError (HTTP 500-series)
            - HTTP 502, 503, 504
        """
        if isinstance(error, AuthenticationError):
            return False

        if isinstance(error, (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)):
            return True

        if isinstance(error, APIStatusError):
            code = getattr(error, "status_code", 0)
            # Retry on 429 and 500-series server errors
            if code == 429 or 500 <= code <= 599:
                return True
            return False

        return False

    def get_wait_time(self, error: Exception, attempt: int) -> float:
        """Calculate wait time respecting Retry-After headers or exponential backoff."""
        retry_after = parse_retry_after(error)
        if retry_after is not None:
            # Respect server's requested delay up to 60s
            return min(60.0, retry_after + random.uniform(0.1, 0.5))

        return calculate_backoff_delay(
            attempt=attempt,
            base_delay=self.base_delay,
            max_delay=self.max_delay,
            backoff_factor=self.backoff_factor,
            jitter=self.jitter,
        )

    # Convenience alias for backwards compatibility
    get_backoff_delay = get_wait_time

