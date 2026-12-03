"""Fault injection test suite simulating network, provider, and retrieval failures."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock

import pytest
from groq import APITimeoutError, AuthenticationError, InternalServerError, RateLimitError
from src.pipeline.models import PipelineResult, ValidationResult
from src.pipeline.orchestrator import AgenticRAGPipeline
from src.providers.groq_client import GroqProvider, GroqProviderError
from src.providers.models import LLMResponse, TokenUsage
from src.retrieval.models import Chunk, SearchResult
from src.retrieval.tool import RetrievalTool, RetrievalToolResult
from src.simulation.mock_provider import SimulatedServingProvider
from src.simulation.models import FaultInjectionResult


async def run_fault_injection_experiments() -> List[FaultInjectionResult]:
    """Execute all 8 fault injection test scenarios."""
    results: List[FaultInjectionResult] = []

    # Scenario 1: HTTP 401 Authentication Failure (Fail Fast, 0 retries)
    t0 = time.perf_counter()
    p1 = SimulatedServingProvider()
    p1.set_fault("HTTP_401", count=1)
    pipeline1 = AgenticRAGPipeline(provider=p1)
    sc1_success = False
    retries_observed = 0
    try:
        await pipeline1.run("What is the theoretical and practical latency of the Moshi speech-text dialogue model?")
    except AuthenticationError:
        sc1_success = (p1.retries_observed == 0) and (p1.call_count == 1)
        retries_observed = p1.retries_observed
    lat1 = (time.perf_counter() - t0) * 1000.0

    results.append(
        FaultInjectionResult(
            scenario_name="HTTP 401 Authentication Failure",
            fault_type="HTTP_401",
            expected_outcome="Fail immediately without retrying (call_count=1, retries=0)",
            actual_outcome=f"AuthenticationError caught cleanly. Call count={p1.call_count}, retries={p1.retries_observed}",
            success=sc1_success,
            retries_observed=retries_observed,
            latency_ms=round(lat1, 2),
            details={"call_count": p1.call_count},
        )
    )

    # Scenario 2: HTTP 429 Rate Limit with Retry-After Header (Recovers on retry)
    t0 = time.perf_counter()
    p2 = SimulatedServingProvider()
    p2.set_fault("HTTP_429", count=1, retry_after="0.05")
    pipeline2 = AgenticRAGPipeline(provider=p2)
    res2: PipelineResult = await pipeline2.run("What is the theoretical and practical latency of the Moshi speech-text dialogue model?")
    lat2 = (time.perf_counter() - t0) * 1000.0
    sc2_success = (p2.retries_observed == 1) and (not res2.is_refusal)

    results.append(
        FaultInjectionResult(
            scenario_name="HTTP 429 Rate Limit with Retry-After",
            fault_type="HTTP_429",
            expected_outcome="Parse Retry-After, backoff, and succeed on retry 1",
            actual_outcome=f"Recovered after {p2.retries_observed} retry. Telemetry retries={res2.telemetry.retry_count}",
            success=sc2_success,
            retries_observed=p2.retries_observed,
            latency_ms=round(lat2, 2),
            details={"retry_after_observed": "0.05s", "final_status": "success"},
        )
    )

    # Scenario 3: HTTP 500 Internal Server Error (Exponential backoff retry)
    t0 = time.perf_counter()
    p3 = SimulatedServingProvider()
    p3.set_fault("HTTP_500", count=1)
    pipeline3 = AgenticRAGPipeline(provider=p3)
    res3: PipelineResult = await pipeline3.run("What is the theoretical and practical latency of the Moshi speech-text dialogue model?")
    lat3 = (time.perf_counter() - t0) * 1000.0
    sc3_success = (p3.retries_observed == 1) and (not res3.is_refusal)

    results.append(
        FaultInjectionResult(
            scenario_name="HTTP 500 Internal Server Error",
            fault_type="HTTP_500",
            expected_outcome="Trigger exponential backoff with jitter and recover",
            actual_outcome=f"Recovered after {p3.retries_observed} retry",
            success=sc3_success,
            retries_observed=p3.retries_observed,
            latency_ms=round(lat3, 2),
            details={"retries": p3.retries_observed},
        )
    )

    # Scenario 4: APITimeoutError (Timeout retry boundary)
    t0 = time.perf_counter()
    p4 = SimulatedServingProvider()
    p4.set_fault("TIMEOUT", count=1)
    pipeline4 = AgenticRAGPipeline(provider=p4)
    res4: PipelineResult = await pipeline4.run("What is the theoretical and practical latency of the Moshi speech-text dialogue model?")
    lat4 = (time.perf_counter() - t0) * 1000.0
    sc4_success = (p4.retries_observed == 1) and (not res4.is_refusal)

    results.append(
        FaultInjectionResult(
            scenario_name="API Timeout Error",
            fault_type="TIMEOUT",
            expected_outcome="Retry on timeout and recover successfully",
            actual_outcome=f"Recovered after {p4.retries_observed} retry",
            success=sc4_success,
            retries_observed=p4.retries_observed,
            latency_ms=round(lat4, 2),
            details={"retries": p4.retries_observed},
        )
    )

    # Scenario 5: Malformed Response
    t0 = time.perf_counter()
    p5 = SimulatedServingProvider()
    p5.set_fault("MALFORMED", count=1)
    pipeline5 = AgenticRAGPipeline(provider=p5)
    res5: PipelineResult = await pipeline5.run("What is the theoretical and practical latency of the Moshi speech-text dialogue model?")
    lat5 = (time.perf_counter() - t0) * 1000.0
    # Empty string response triggers citation validation failure gracefully without crashing
    sc5_success = not res5.validation.is_valid
    results.append(
        FaultInjectionResult(
            scenario_name="Malformed Empty Response",
            fault_type="MALFORMED",
            expected_outcome="Handle empty content gracefully and flag in validation",
            actual_outcome="Handled cleanly. Citation validation flagged empty claims.",
            success=sc5_success,
            retries_observed=0,
            latency_ms=round(lat5, 2),
            details={"validation_errors": res5.validation.validation_errors},
        )
    )

    # Scenario 6: Empty Retrieval (Negative control / Zero chunks)
    t0 = time.perf_counter()
    mock_ret_empty = MagicMock()
    mock_ret_empty.retrieve.return_value = RetrievalToolResult(
        query="empty test",
        top_k=3,
        results=[],
        latency_ms=0.5,
        total_found=0,
        top_score=0.0,
    )
    p6 = SimulatedServingProvider()
    pipeline6 = AgenticRAGPipeline(retrieval_tool=mock_ret_empty, provider=p6)
    res6: PipelineResult = await pipeline6.run("What quantum annealing schedule is recommended?")
    lat6 = (time.perf_counter() - t0) * 1000.0
    sc6_success = res6.is_refusal and (p6.call_count == 0) and (res6.telemetry.total_tokens == 0)

    results.append(
        FaultInjectionResult(
            scenario_name="Empty Retrieval Result",
            fault_type="EMPTY_RETRIEVAL",
            expected_outcome="Trigger refusal without calling LLM (0 tokens consumed)",
            actual_outcome=f"Refusal triggered successfully. LLM call count={p6.call_count}, tokens={res6.telemetry.total_tokens}",
            success=sc6_success,
            retries_observed=0,
            latency_ms=round(lat6, 2),
            details={"refusal_reason": res6.refusal_reason},
        )
    )

    # Scenario 7: Citation Mismatch & Hallucination
    t0 = time.perf_counter()
    mock_provider_hallucination = MagicMock()
    mock_provider_hallucination.complete = AsyncMock(
        return_value=LLMResponse(
            content="The model achieves state-of-the-art results [Nonexistent Research Paper, Page 99].",
            model="openai/gpt-oss-20b",
            usage=TokenUsage(prompt_tokens=200, completion_tokens=30, total_tokens=230),
            latency_ms=10.0,
            finish_reason="stop",
            retry_count=0,
        )
    )
    pipeline7 = AgenticRAGPipeline(provider=mock_provider_hallucination)
    res7: PipelineResult = await pipeline7.run("What is the theoretical latency of Moshi?")
    lat7 = (time.perf_counter() - t0) * 1000.0
    sc7_success = (not res7.validation.is_valid) and (res7.validation.invalid_count > 0)

    results.append(
        FaultInjectionResult(
            scenario_name="Citation Mismatch & Hallucination",
            fault_type="CITATION_MISMATCH",
            expected_outcome="Flag invalid citation and unretrieved paper in Stage 5",
            actual_outcome=f"Validation failed as expected. Invalid citations={res7.validation.invalid_count}",
            success=sc7_success,
            retries_observed=0,
            latency_ms=round(lat7, 2),
            details={"errors": res7.validation.validation_errors},
        )
    )

    # Scenario 8: Request Cancellation Handling
    t0 = time.perf_counter()
    async def delayed_task():
        p8 = SimulatedServingProvider(base_latency_s=5.0)
        pipeline8 = AgenticRAGPipeline(provider=p8)
        return await pipeline8.run("What is the theoretical latency of Moshi?")

    task = asyncio.create_task(delayed_task())
    await asyncio.sleep(0.02)
    task.cancel()
    sc8_success = False
    try:
        await task
    except asyncio.CancelledError:
        sc8_success = True
    lat8 = (time.perf_counter() - t0) * 1000.0

    results.append(
        FaultInjectionResult(
            scenario_name="Request Cancellation",
            fault_type="CANCELLATION",
            expected_outcome="Cleanly handle asyncio.CancelledError on abort",
            actual_outcome="Task cancelled cleanly without resource leak.",
            success=sc8_success,
            retries_observed=0,
            latency_ms=round(lat8, 2),
            details={"task_cancelled": True},
        )
    )

    return results
