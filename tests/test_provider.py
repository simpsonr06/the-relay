"""Unit tests for GroqProvider, RetryPolicy, and streaming with full mocking."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from groq import (
    APITimeoutError,
    AuthenticationError,
    InternalServerError,
    RateLimitError,
)
from src.providers.groq_client import GroqProvider, GroqProviderError
from src.providers.models import LLMResponse, StreamChunk
from src.providers.retry import (
    RetryPolicy,
    calculate_backoff_delay,
    parse_retry_after,
    sanitize_error_message,
)
from src.relay.config import RelayConfig


@pytest.fixture
def mock_config(tmp_path):
    """Fixture providing clean RelayConfig with dummy key."""
    return RelayConfig(
        groq_api_key="gsk_mock_test_key_for_unit_tests_only",
        groq_model="openai/gpt-oss-20b",
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        raw_data_dir=tmp_path / "data" / "raw",
        processed_data_dir=tmp_path / "data" / "processed",
        results_data_dir=tmp_path / "data" / "results",
        papers_dir=tmp_path / "papers",
        reports_dir=tmp_path / "reports",
        docs_dir=tmp_path / "docs",
    )


def test_sanitize_error_message():
    """Verify that sensitive API tokens are stripped from error logs."""
    raw = "Failed with gsk_secretToken123456789 and Bearer secretBearer123456"
    sanitized = sanitize_error_message(raw)
    assert "gsk_secretToken123456789" not in sanitized
    assert "secretBearer123456" not in sanitized
    assert "gsk_***" in sanitized
    assert "Bearer ***" in sanitized


def test_calculate_backoff_delay():
    """Verify exponential backoff calculation with and without jitter."""
    d0_nojitter = calculate_backoff_delay(attempt=0, base_delay=1.0, jitter=False)
    d1_nojitter = calculate_backoff_delay(attempt=1, base_delay=1.0, jitter=False)
    d2_nojitter = calculate_backoff_delay(attempt=2, base_delay=1.0, jitter=False)

    assert d0_nojitter == 1.0
    assert d1_nojitter == 2.0
    assert d2_nojitter == 4.0

    # With jitter, delay stays bounded within [0.1, max_delay]
    d_jitter = calculate_backoff_delay(attempt=2, base_delay=1.0, max_delay=5.0, jitter=True)
    assert 0.1 <= d_jitter <= 4.0


def test_parse_retry_after_header():
    """Verify Retry-After extraction from response headers."""
    mock_resp = MagicMock()
    mock_resp.headers = {"retry-after": "3.5"}
    err = RateLimitError(message="Rate limit", response=mock_resp, body=None)

    extracted = parse_retry_after(err)
    assert extracted == 3.5

    # Missing header returns None
    mock_resp_empty = MagicMock()
    mock_resp_empty.headers = {}
    err2 = RateLimitError(message="Rate limit", response=mock_resp_empty, body=None)
    assert parse_retry_after(err2) is None


def test_retry_policy_classification():
    """Verify retryable vs non-retryable exception classification."""
    policy = RetryPolicy(max_retries=2)

    # 401 is never retryable
    auth_err = AuthenticationError(message="Invalid token", response=MagicMock(), body=None)
    assert not policy.is_retryable(auth_err)

    # 429 is retryable
    rate_err = RateLimitError(message="Too many requests", response=MagicMock(), body=None)
    assert policy.is_retryable(rate_err)

    # Timeout is retryable
    timeout_err = APITimeoutError(request=MagicMock())
    assert policy.is_retryable(timeout_err)

    # 500 is retryable
    server_err = InternalServerError(message="Internal error", response=MagicMock(), body=None)
    assert policy.is_retryable(server_err)


def test_provider_repr_masks_credentials(mock_config):
    """Verify that GroqProvider repr never contains the secret key."""
    provider = GroqProvider(config=mock_config)
    repr_str = repr(provider)
    assert mock_config.groq_api_key not in repr_str
    assert "openai/gpt-oss-20b" in repr_str


def test_successful_async_completion(mock_config):
    """Verify complete() maps response fields and usage accurately."""
    async def _test():
        mock_async_client = AsyncMock()

        mock_chat_completion = MagicMock()
        mock_chat_completion.id = "req_test_123"
        mock_chat_completion.model = "openai/gpt-oss-20b"
        mock_choice = MagicMock()
        mock_choice.message.content = "Attention computes pairwise tokens in parallel."
        mock_choice.message.reasoning = None
        mock_choice.finish_reason = "stop"
        mock_chat_completion.choices = [mock_choice]
        mock_chat_completion.usage.prompt_tokens = 50
        mock_chat_completion.usage.completion_tokens = 25
        mock_chat_completion.usage.total_tokens = 75

        mock_async_client.chat.completions.create.return_value = mock_chat_completion

        provider = GroqProvider(config=mock_config, async_client=mock_async_client)
        resp = await provider.complete([{"role": "user", "content": "Explain attention."}])

        assert isinstance(resp, LLMResponse)
        assert resp.content == "Attention computes pairwise tokens in parallel."
        assert resp.prompt_tokens == 50
        assert resp.completion_tokens == 25
        assert resp.total_tokens == 75
        assert resp.request_id == "req_test_123"
        assert resp.retry_count == 0

    asyncio.run(_test())


def test_authentication_error_fails_immediately_without_retry(mock_config):
    """Verify AuthenticationError terminates without retrying."""
    async def _test():
        mock_async_client = AsyncMock()
        mock_async_client.chat.completions.create.side_effect = AuthenticationError(
            message="Invalid API Key gsk_secret123",
            response=MagicMock(),
            body=None,
        )

        provider = GroqProvider(config=mock_config, async_client=mock_async_client)

        with pytest.raises(AuthenticationError) as exc_info:
            await provider.complete([{"role": "user", "content": "Hi"}])

        assert "gsk_secret123" not in str(exc_info.value)
        assert mock_async_client.chat.completions.create.call_count == 1

    asyncio.run(_test())


def test_rate_limit_retries_and_succeeds(mock_config):
    """Verify RateLimitError triggers exponential backoff and succeeds on second attempt."""
    async def _test():
        mock_async_client = AsyncMock()

        mock_success = MagicMock()
        mock_success.id = "req_success"
        mock_success.model = "openai/gpt-oss-20b"
        mock_choice = MagicMock()
        mock_choice.message.content = "Success after retry"
        mock_choice.finish_reason = "stop"
        mock_success.choices = [mock_choice]
        mock_success.usage.prompt_tokens = 10
        mock_success.usage.completion_tokens = 5
        mock_success.usage.total_tokens = 15

        mock_async_client.chat.completions.create.side_effect = [
            RateLimitError(message="Rate limit exceeded", response=MagicMock(), body=None),
            mock_success,
        ]

        policy = RetryPolicy(max_retries=2, base_delay=0.01, max_delay=0.05, jitter=False)
        provider = GroqProvider(config=mock_config, async_client=mock_async_client, retry_policy=policy)

        resp = await provider.complete([{"role": "user", "content": "Hi"}])
        assert resp.content == "Success after retry"
        assert resp.retry_count == 1
        assert mock_async_client.chat.completions.create.call_count == 2

    asyncio.run(_test())


def test_retry_boundary_stops_at_max_retries(mock_config):
    """Verify that retries strictly stop after max_retries attempts."""
    async def _test():
        mock_async_client = AsyncMock()
        mock_async_client.chat.completions.create.side_effect = APITimeoutError(request=MagicMock())

        policy = RetryPolicy(max_retries=2, base_delay=0.01, max_delay=0.02, jitter=False)
        provider = GroqProvider(config=mock_config, async_client=mock_async_client, retry_policy=policy)

        with pytest.raises(GroqProviderError) as exc_info:
            await provider.complete([{"role": "user", "content": "Hi"}])

        assert "failed after 2 retries" in str(exc_info.value)
        assert mock_async_client.chat.completions.create.call_count == 3

    asyncio.run(_test())


def test_streaming_response_processing(mock_config):
    """Verify streaming generator yields incremental StreamChunks."""
    async def _test():
        mock_async_client = AsyncMock()

        chunk1 = MagicMock()
        chunk1.choices = [MagicMock(delta=MagicMock(content="Hello "), finish_reason=None)]

        chunk2 = MagicMock()
        chunk2.choices = [MagicMock(delta=MagicMock(content="World!"), finish_reason="stop")]

        async def mock_stream_iter():
            yield chunk1
            yield chunk2

        mock_async_client.chat.completions.create.return_value = mock_stream_iter()

        provider = GroqProvider(config=mock_config, async_client=mock_async_client)
        collected = []
        async for chunk in provider.stream([{"role": "user", "content": "Hi"}]):
            assert isinstance(chunk, StreamChunk)
            collected.append(chunk.delta)

        assert "".join(collected) == "Hello World!"

    asyncio.run(_test())
