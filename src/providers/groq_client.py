"""Official Groq SDK wrapper with asynchronous support and explicit retry observability."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Union

from groq import AsyncGroq, Groq
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

from src.providers.models import LLMResponse, StreamChunk, TokenUsage
from src.providers.retry import RetryPolicy, sanitize_error_message
from src.relay.config import RelayConfig, get_config

logger = logging.getLogger(__name__)


class GroqProviderError(RuntimeError):
    """Raised when an unrecoverable Groq inference failure occurs."""
    pass


class GroqProvider:
    """Production-grade wrapper for Groq inference with observable retries and latency tracking."""

    def __init__(
        self,
        config: Optional[RelayConfig] = None,
        retry_policy: Optional[RetryPolicy] = None,
        timeout: float = 30.0,
        async_client: Optional[AsyncGroq] = None,
        sync_client: Optional[Groq] = None,
    ) -> None:
        self.config = config or get_config(require_api_key=True)
        self.retry_policy = retry_policy or RetryPolicy()
        self.timeout = timeout

        # Initialize clients with hidden SDK retries disabled (max_retries=0)
        self._async_client = async_client or AsyncGroq(
            api_key=self.config.groq_api_key,
            timeout=self.timeout,
            max_retries=0,
        )
        self._sync_client = sync_client or Groq(
            api_key=self.config.groq_api_key,
            timeout=self.timeout,
            max_retries=0,
        )

    @property
    def default_model(self) -> str:
        return self.config.groq_model

    def __repr__(self) -> str:
        return (
            f"GroqProvider(model='{self.default_model}', "
            f"timeout={self.timeout}s, "
            f"max_retries={self.retry_policy.max_retries})"
        )

    async def complete(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1000,
        **kwargs: Any,
    ) -> LLMResponse:
        """Execute an asynchronous chat completion with explicit, observable retries.

        Args:
            messages: List of role-content message dictionaries.
            model: Target model ID (defaults to configured model).
            temperature: Sampling temperature (0.0 to 1.0).
            max_tokens: Maximum token generation budget.

        Returns:
            Structured LLMResponse containing text, usage, latency, and request ID.

        Raises:
            GroqProviderError: On terminal failure or exhausted retries.
            AuthenticationError: On invalid API credentials.
        """
        target_model = model or self.default_model
        t0 = time.perf_counter()
        retries_occurred = 0

        for attempt in range(self.retry_policy.max_retries + 1):
            try:
                response = await self._async_client.chat.completions.create(
                    model=target_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0

                choice = response.choices[0]
                content = choice.message.content or ""
                # If content is empty but model emitted reasoning, preserve it
                if not content.strip():
                    reasoning = getattr(choice.message, "reasoning", None)
                    if reasoning:
                        content = reasoning.strip()

                finish_reason = choice.finish_reason or "stop"
                prompt_toks = response.usage.prompt_tokens if response.usage else 0
                comp_toks = response.usage.completion_tokens if response.usage else 0
                total_toks = response.usage.total_tokens if response.usage else (prompt_toks + comp_toks)

                req_id = getattr(response, "id", None)

                return LLMResponse(
                    content=content,
                    model=response.model or target_model,
                    usage=TokenUsage(
                        prompt_tokens=prompt_toks,
                        completion_tokens=comp_toks,
                        total_tokens=total_toks,
                    ),
                    latency_ms=round(latency_ms, 2),
                    finish_reason=finish_reason,
                    request_id=req_id,
                    retry_count=retries_occurred,
                )

            except AuthenticationError as e:
                # 401 is strictly non-retryable
                sanitized_msg = sanitize_error_message(str(e))
                logger.error(f"[GroqProvider] Authentication error (non-retryable): {sanitized_msg}")
                raise AuthenticationError(
                    message=f"Groq authentication failed: {sanitized_msg}",
                    response=getattr(e, "response", None),
                    body=getattr(e, "body", None),
                ) from None

            except Exception as e:
                sanitized_msg = sanitize_error_message(str(e))
                is_retryable = self.retry_policy.is_retryable(e)

                if is_retryable and attempt < self.retry_policy.max_retries:
                    wait_time = self.retry_policy.get_wait_time(e, attempt)
                    retries_occurred += 1
                    logger.warning(
                        f"[GroqProvider] Retryable error ({type(e).__name__}): {sanitized_msg}. "
                        f"Attempt {attempt + 1}/{self.retry_policy.max_retries}. "
                        f"Backing off for {wait_time:.2f}s..."
                    )
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(
                        f"[GroqProvider] Terminal failure after {attempt} retries: {sanitized_msg}"
                    )
                    raise GroqProviderError(
                        f"Groq inference failed after {retries_occurred} retries: {sanitized_msg}"
                    ) from e

        raise GroqProviderError("Exhausted retry loop without response.")

    def complete_sync(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1000,
        **kwargs: Any,
    ) -> LLMResponse:
        """Synchronous variant of complete() with identical observable retry semantics."""
        target_model = model or self.default_model
        t0 = time.perf_counter()
        retries_occurred = 0

        for attempt in range(self.retry_policy.max_retries + 1):
            try:
                response = self._sync_client.chat.completions.create(
                    model=target_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0

                choice = response.choices[0]
                content = choice.message.content or ""
                if not content.strip():
                    reasoning = getattr(choice.message, "reasoning", None)
                    if reasoning:
                        content = reasoning.strip()

                finish_reason = choice.finish_reason or "stop"
                prompt_toks = response.usage.prompt_tokens if response.usage else 0
                comp_toks = response.usage.completion_tokens if response.usage else 0
                total_toks = response.usage.total_tokens if response.usage else (prompt_toks + comp_toks)

                req_id = getattr(response, "id", None)

                return LLMResponse(
                    content=content,
                    model=response.model or target_model,
                    usage=TokenUsage(
                        prompt_tokens=prompt_toks,
                        completion_tokens=comp_toks,
                        total_tokens=total_toks,
                    ),
                    latency_ms=round(latency_ms, 2),
                    finish_reason=finish_reason,
                    request_id=req_id,
                    retry_count=retries_occurred,
                )

            except AuthenticationError as e:
                sanitized_msg = sanitize_error_message(str(e))
                raise AuthenticationError(
                    message=f"Groq authentication failed: {sanitized_msg}",
                    response=getattr(e, "response", None),
                    body=getattr(e, "body", None),
                ) from None

            except Exception as e:
                sanitized_msg = sanitize_error_message(str(e))
                is_retryable = self.retry_policy.is_retryable(e)

                if is_retryable and attempt < self.retry_policy.max_retries:
                    wait_time = self.retry_policy.get_wait_time(e, attempt)
                    retries_occurred += 1
                    time.sleep(wait_time)
                else:
                    raise GroqProviderError(
                        f"Groq inference failed after {retries_occurred} retries: {sanitized_msg}"
                    ) from e

        raise GroqProviderError("Exhausted retry loop without response.")

    async def stream(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1000,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Execute an asynchronous streaming completion yielding incremental token chunks."""
        target_model = model or self.default_model
        t0 = time.perf_counter()
        chunk_idx = 0

        try:
            stream_obj = await self._async_client.chat.completions.create(
                model=target_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                **kwargs,
            )

            async for chunk in stream_obj:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta.content or ""
                finish_reason = choice.finish_reason
                chunk_idx += 1
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                yield StreamChunk(
                    delta=delta,
                    is_final=finish_reason is not None,
                    finish_reason=finish_reason,
                    chunk_index=chunk_idx,
                    latency_from_start_ms=round(elapsed_ms, 2),
                )

        except Exception as e:
            sanitized_msg = sanitize_error_message(str(e))
            raise GroqProviderError(f"Streaming inference error: {sanitized_msg}") from e

