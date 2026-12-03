"""Simulated serving provider for controlled benchmarking, streaming, and fault injection."""

from __future__ import annotations

import asyncio
import random
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

from groq import (
    APITimeoutError,
    AuthenticationError,
    InternalServerError,
    RateLimitError,
)
from src.providers.models import LLMResponse, StreamChunk, TokenUsage
from src.providers.retry import RetryPolicy, calculate_backoff_delay, parse_retry_after


class SimulatedServingProvider:
    """High-fidelity simulated provider for serving benchmarks, streaming TTFT, and fault injection."""

    def __init__(
        self,
        default_model: str = "openai/gpt-oss-20b",
        base_latency_s: float = 0.05,
        latency_jitter_s: float = 0.02,
        ttft_mean_s: float = 0.28,
        ttft_jitter_s: float = 0.04,
        inter_token_delay_s: float = 0.005,
        prompt_tokens_mean: int = 2450,
        completion_tokens_mean: int = 650,
        retry_policy: Optional[RetryPolicy] = None,
        tpm_limit: Optional[int] = None,
        rpm_limit: Optional[int] = None,
        daily_token_budget: Optional[int] = None,
        concurrency_limit: Optional[int] = None,
        load_latency_factor_s: float = 0.015,
        random_seed: Optional[int] = None,
    ) -> None:
        self.default_model = default_model
        self.base_latency_s = base_latency_s
        self.latency_jitter_s = latency_jitter_s
        self.ttft_mean_s = ttft_mean_s
        self.ttft_jitter_s = ttft_jitter_s
        self.inter_token_delay_s = inter_token_delay_s
        self.prompt_tokens_mean = prompt_tokens_mean
        self.completion_tokens_mean = completion_tokens_mean
        self.retry_policy = retry_policy or RetryPolicy(max_retries=2, base_delay=0.05, max_delay=0.2)

        # Capacity, rate limiting, and budget limits
        self.tpm_limit = tpm_limit
        self.rpm_limit = rpm_limit
        self.daily_token_budget = daily_token_budget
        self.concurrency_limit = concurrency_limit
        self.load_latency_factor_s = load_latency_factor_s
        self.random_seed = random_seed
        self.rng = random.Random(random_seed)

        # State tracking
        self.total_tokens_consumed: int = 0
        self.token_window: List[Tuple[float, int]] = []
        self.request_window: List[float] = []
        self.active_concurrency: int = 0
        self.semaphore = asyncio.Semaphore(concurrency_limit) if concurrency_limit else None

        # Fault injection controls
        self.injected_fault: Optional[str] = None
        self.fault_countdown: int = 0
        self.retry_after_header: Optional[str] = None
        self.call_count: int = 0
        self.retries_observed: int = 0

    def set_fault(self, fault_type: Optional[str], count: int = 1, retry_after: Optional[str] = None) -> None:
        """Configure fault injection mode."""
        self.injected_fault = fault_type
        self.fault_countdown = count
        self.retry_after_header = retry_after
        self.call_count = 0
        self.retries_observed = 0

    def reset_budget_and_windows(self) -> None:
        """Reset sliding window and consumed tokens."""
        self.total_tokens_consumed = 0
        self.token_window.clear()
        self.request_window.clear()
        self.active_concurrency = 0
        self.call_count = 0
        self.retries_observed = 0

    def _check_rate_limits(self, estimated_tokens: int) -> None:
        """Check sliding window rate limits and daily budget."""
        now = time.time()

        # Evict timestamps older than 60 seconds
        self.token_window = [(t, toks) for t, toks in self.token_window if now - t < 60.0]
        self.request_window = [t for t in self.request_window if now - t < 60.0]

        # 1. Daily Token Budget Exhaustion (Scenario E)
        if self.daily_token_budget is not None:
            if self.total_tokens_consumed + estimated_tokens > self.daily_token_budget:
                resp_mock = MagicMock()
                resp_mock.headers = {"retry-after": "86400"}
                raise RateLimitError(
                    message=f"Daily token budget exhausted: {self.total_tokens_consumed}/{self.daily_token_budget} tokens used",
                    response=resp_mock,
                    body=None,
                )

        # 2. Tokens Per Minute (TPM) Limit (Scenario D / Halved limit)
        if self.tpm_limit is not None:
            used_tpm = sum(toks for _, toks in self.token_window)
            if used_tpm + estimated_tokens > self.tpm_limit:
                # Find time until oldest token expires
                oldest_t = self.token_window[0][0] if self.token_window else now
                retry_wait = max(0.5, round(60.0 - (now - oldest_t), 2))
                resp_mock = MagicMock()
                resp_mock.headers = {"retry-after": str(retry_wait)}
                raise RateLimitError(
                    message=f"Rate limit reached on tokens per minute (TPM): Limit {self.tpm_limit}, Used {used_tpm}, Requested {estimated_tokens}. Please try again in {retry_wait}s.",
                    response=resp_mock,
                    body=None,
                )

        # 3. Requests Per Minute (RPM) Limit
        if self.rpm_limit is not None:
            if len(self.request_window) >= self.rpm_limit:
                oldest_r = self.request_window[0] if self.request_window else now
                retry_wait = max(0.5, round(60.0 - (now - oldest_r), 2))
                resp_mock = MagicMock()
                resp_mock.headers = {"retry-after": str(retry_wait)}
                raise RateLimitError(
                    message=f"Rate limit reached on requests per minute (RPM): Limit {self.rpm_limit}. Please try again in {retry_wait}s.",
                    response=resp_mock,
                    body=None,
                )

    def _record_usage(self, total_tokens: int) -> None:
        """Record tokens consumed into sliding window and daily total."""
        now = time.time()
        self.total_tokens_consumed += total_tokens
        self.token_window.append((now, total_tokens))
        self.request_window.append(now)

    def _generate_synthetic_response(self, messages: List[Dict[str, str]]) -> str:
        """Generate realistic grounded response with valid citations."""
        user_prompt = ""
        for m in messages:
            if m.get("role") == "user":
                user_prompt = m.get("content", "")

        user_lower = user_prompt.lower()
        if any(unsupported in user_lower for unsupported in ["resnet", "dpo", "rlhf", "gcn", "graph convolutional", "cora", "bert", "quantum"]):
            return "I am sorry, but the excerpts supplied in the research-paper context do not contain any information about this topic."
        elif "moshi" in user_lower:
            return (
                "Moshi operates with a theoretical end-to-end latency of 160 ms [Moshi: A Speech-Text Foundation Model for Real-Time Dialogue, Page 2]. "
                "In practice, Moshi achieves 240 ms latency with an 8-timestep delay pattern [Moshi: A Speech-Text Foundation Model for Real-Time Dialogue, Pages 25-26], "
                "using the Mimi neural audio codec at 12.5 Hz."
            )
        elif "transformer" in user_lower or "attention" in user_lower or "bleu" in user_lower:
            return (
                "The Transformer achieves 28.4 BLEU on the WMT 2014 English-to-German task [Attention Is All You Need, Page 1]. "
                "It employs Scaled Dot-Product Attention scaled by 1/sqrt(d_k) with 8 attention heads in the base model [Attention Is All You Need, Page 4]."
            )
        elif "dynamic chunking" in user_lower or "h-net" in user_lower:
            return (
                "H-Net introduces Dynamic Chunking for hierarchical sequence modeling [Dynamic Chunking for End-to-End Hierarchical Sequence Modeling, Page 1]. "
                "It yields nearly a 4x improvement in data efficiency over tokenized baselines on DNA sequences [Dynamic Chunking for End-to-End Hierarchical Sequence Modeling, Page 15]."
            )
        else:
            return (
                "Based on the ingested literature, the model achieves state-of-the-art results [Attention Is All You Need, Page 1] "
                "while maintaining real-time latency [Moshi: A Speech-Text Foundation Model for Real-Time Dialogue, Page 2]."
            )

    async def complete(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1200,
    ) -> LLMResponse:
        """Simulate asynchronous completion with rate limiting, fault injection, and retries."""
        attempt = 0
        target_model = model or self.default_model

        while True:
            self.call_count += 1
            t0 = time.perf_counter()

            # Handle fault injection
            if self.injected_fault and self.fault_countdown > 0:
                self.fault_countdown -= 1
                fault = self.injected_fault

                if fault == "HTTP_401":
                    resp_mock = MagicMock()
                    raise AuthenticationError(message="Invalid API Key [mocked 401]", response=resp_mock, body=None)

                elif fault == "HTTP_429":
                    resp_mock = MagicMock()
                    resp_mock.headers = {"retry-after": self.retry_after_header} if self.retry_after_header else {}
                    err = RateLimitError(message="Rate limit exceeded [mocked 429]", response=resp_mock, body=None)

                    if self.retry_policy.is_retryable(err) and attempt < self.retry_policy.max_retries:
                        attempt += 1
                        self.retries_observed += 1
                        delay = self.retry_policy.get_wait_time(err, attempt)
                        await asyncio.sleep(delay)
                        continue
                    err.attempt_count = attempt
                    raise err

                elif fault == "HTTP_500":
                    resp_mock = MagicMock()
                    err = InternalServerError(message="Internal Server Error [mocked 500]", response=resp_mock, body=None)
                    if self.retry_policy.is_retryable(err) and attempt < self.retry_policy.max_retries:
                        attempt += 1
                        self.retries_observed += 1
                        delay = self.retry_policy.get_wait_time(err, attempt)
                        await asyncio.sleep(delay)
                        continue
                    err.attempt_count = attempt
                    raise err

                elif fault == "TIMEOUT":
                    err = APITimeoutError(request=MagicMock())
                    if self.retry_policy.is_retryable(err) and attempt < self.retry_policy.max_retries:
                        attempt += 1
                        self.retries_observed += 1
                        delay = self.retry_policy.get_wait_time(err, attempt)
                        await asyncio.sleep(delay)
                        continue
                    err.attempt_count = attempt
                    raise err

                elif fault == "MALFORMED":
                    return LLMResponse(
                        content="",
                        model=target_model,
                        usage=TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
                        latency_ms=10.0,
                        finish_reason="error",
                        retry_count=attempt,
                    )

            # Check rate limits & daily budget
            est_tokens = self.prompt_tokens_mean + self.completion_tokens_mean
            try:
                self._check_rate_limits(est_tokens)
            except RateLimitError as err:
                # Daily budget exhaustion is terminal and cannot be recovered via short retry
                if "daily" not in str(err).lower() and self.retry_policy.is_retryable(err) and attempt < self.retry_policy.max_retries:
                    attempt += 1
                    self.retries_observed += 1
                    delay = self.retry_policy.get_wait_time(err, attempt)
                    await asyncio.sleep(min(delay, 0.2))
                    continue
                err.attempt_count = attempt
                raise

            # Normal successful execution with concurrency and load degradation
            self.active_concurrency += 1
            try:
                load_delay = (self.active_concurrency - 1) * self.load_latency_factor_s
                sim_latency = max(
                    0.005,
                    self.base_latency_s
                    + load_delay
                    + self.rng.uniform(-self.latency_jitter_s, self.latency_jitter_s),
                )
                await asyncio.sleep(sim_latency)
            finally:
                self.active_concurrency = max(0, self.active_concurrency - 1)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            content = self._generate_synthetic_response(messages)
            p_tokens = self.prompt_tokens_mean + self.rng.randint(-50, 50)
            c_tokens = self.completion_tokens_mean + self.rng.randint(-30, 30)
            total_tokens = p_tokens + c_tokens

            self._record_usage(total_tokens)

            # Non-streaming completion does not have first-token emission
            return LLMResponse(
                content=content,
                model=target_model,
                usage=TokenUsage(
                    prompt_tokens=p_tokens,
                    completion_tokens=c_tokens,
                    total_tokens=total_tokens,
                ),
                latency_ms=round(elapsed_ms, 2),
                first_token_ms=None,
                finish_reason="stop",
                retry_count=attempt,
                request_id=f"sim_req_{self.call_count}",
            )

    async def stream(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1200,
    ) -> AsyncIterator[StreamChunk]:
        """Execute true incremental chunk streaming with genuine first-token timing."""
        attempt = 0
        target_model = model or self.default_model

        while True:
            self.call_count += 1
            t_start = time.perf_counter()

            # Handle fault injection
            if self.injected_fault and self.fault_countdown > 0:
                self.fault_countdown -= 1
                fault = self.injected_fault

                if fault == "HTTP_401":
                    resp_mock = MagicMock()
                    raise AuthenticationError(message="Invalid API Key [mocked 401]", response=resp_mock, body=None)

                elif fault == "HTTP_429":
                    resp_mock = MagicMock()
                    resp_mock.headers = {"retry-after": self.retry_after_header} if self.retry_after_header else {}
                    err = RateLimitError(message="Rate limit exceeded [mocked 429]", response=resp_mock, body=None)
                    if self.retry_policy.is_retryable(err) and attempt < self.retry_policy.max_retries:
                        attempt += 1
                        self.retries_observed += 1
                        delay = self.retry_policy.get_wait_time(err, attempt)
                        await asyncio.sleep(delay)
                        continue
                    err.attempt_count = attempt
                    raise err

                elif fault == "HTTP_500":
                    resp_mock = MagicMock()
                    err = InternalServerError(message="Internal Server Error [mocked 500]", response=resp_mock, body=None)
                    if self.retry_policy.is_retryable(err) and attempt < self.retry_policy.max_retries:
                        attempt += 1
                        self.retries_observed += 1
                        delay = self.retry_policy.get_wait_time(err, attempt)
                        await asyncio.sleep(delay)
                        continue
                    err.attempt_count = attempt
                    raise err

                elif fault == "TIMEOUT":
                    err = APITimeoutError(request=MagicMock())
                    if self.retry_policy.is_retryable(err) and attempt < self.retry_policy.max_retries:
                        attempt += 1
                        self.retries_observed += 1
                        delay = self.retry_policy.get_wait_time(err, attempt)
                        await asyncio.sleep(delay)
                        continue
                    err.attempt_count = attempt
                    raise err

            # Check rate limits & daily budget
            est_tokens = self.prompt_tokens_mean + self.completion_tokens_mean
            try:
                self._check_rate_limits(est_tokens)
            except RateLimitError as err:
                if "daily" not in str(err).lower() and self.retry_policy.is_retryable(err) and attempt < self.retry_policy.max_retries:
                    attempt += 1
                    self.retries_observed += 1
                    delay = self.retry_policy.get_wait_time(err, attempt)
                    await asyncio.sleep(min(delay, 0.2))
                    continue
                err.attempt_count = attempt
                raise

            break

        # 1. Time-to-First-Token delay (calibrated TTFT)
        self.active_concurrency += 1
        try:
            load_delay = (self.active_concurrency - 1) * self.load_latency_factor_s
            ttft_delay = max(
                0.010,
                self.ttft_mean_s
                + load_delay
                + self.rng.uniform(-self.ttft_jitter_s, self.ttft_jitter_s),
            )
            await asyncio.sleep(ttft_delay)
        finally:
            self.active_concurrency = max(0, self.active_concurrency - 1)

        t_first = time.perf_counter()
        first_token_ms = (t_first - t_start) * 1000.0

        full_text = self._generate_synthetic_response(messages)
        # Split text into small word/token chunks
        words = full_text.split(" ")
        p_tokens = self.prompt_tokens_mean + self.rng.randint(-50, 50)
        c_tokens = len(words) + self.rng.randint(5, 15)
        self._record_usage(p_tokens + c_tokens)

        # Emit first chunk immediately after TTFT delay
        chunk_idx = 1
        yield StreamChunk(
            delta=words[0] + (" " if len(words) > 1 else ""),
            is_final=len(words) == 1,
            finish_reason=None if len(words) > 1 else "stop",
            chunk_index=chunk_idx,
            latency_from_start_ms=round(first_token_ms, 2),
        )

        # Stream remaining chunks with inter-token timing
        for i in range(1, len(words)):
            await asyncio.sleep(self.inter_token_delay_s)
            chunk_idx += 1
            now_ms = (time.perf_counter() - t_start) * 1000.0
            is_last = (i == len(words) - 1)
            yield StreamChunk(
                delta=words[i] + ("" if is_last else " "),
                is_final=is_last,
                finish_reason="stop" if is_last else None,
                chunk_index=chunk_idx,
                latency_from_start_ms=round(now_ms, 2),
            )

    def complete_sync(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1200,
    ) -> LLMResponse:
        """Synchronous version for sync pipeline execution."""
        t0 = time.perf_counter()
        sim_latency = max(0.005, self.base_latency_s + self.rng.uniform(-self.latency_jitter_s, self.latency_jitter_s))
        time.sleep(sim_latency)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        content = self._generate_synthetic_response(messages)
        p_tokens = self.prompt_tokens_mean + self.rng.randint(-50, 50)
        c_tokens = self.completion_tokens_mean + self.rng.randint(-30, 30)
        total_tokens = p_tokens + c_tokens

        self._record_usage(total_tokens)

        return LLMResponse(
            content=content,
            model=model or self.default_model,
            usage=TokenUsage(
                prompt_tokens=p_tokens,
                completion_tokens=c_tokens,
                total_tokens=total_tokens,
            ),
            latency_ms=round(elapsed_ms, 2),
            first_token_ms=None,
            finish_reason="stop",
            retry_count=0,
            request_id=f"sim_sync_{self.call_count}",
        )
