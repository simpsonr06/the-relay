"""Tests for serving simulation, concurrency limits, claim-to-evidence validation, and fault handling."""

import asyncio
from unittest.mock import AsyncMock, MagicMock
import pytest

from groq import AuthenticationError, RateLimitError
from src.pipeline.models import PipelineResult, ValidationResult
from src.pipeline.orchestrator import AgenticRAGPipeline
from src.pipeline.validator import CitationValidator
from src.providers.models import LLMResponse, TokenUsage
from src.retrieval.indexer import BM25Index
from src.retrieval.models import Chunk, RetrievalConfig, SearchResult
from src.retrieval.tool import RetrievalTool, RetrievalToolResult
from src.simulation.concurrency_runner import (
    ConcurrencyBenchmarkRunner,
    calculate_latency_summary,
)
from src.simulation.mock_provider import SimulatedServingProvider


@pytest.fixture
def moshi_chunk():
    return Chunk(
        chunk_id="2410.00037v1_B_0036",
        paper_id="2410.00037v1",
        paper_title="Moshi: A Speech-Text Foundation Model for Real-Time Dialogue",
        text=(
            "We settle on a theoretical latency of 160ms by pretraining Moshi with an acoustic delay of 2 "
            "and finetuning it with an acoustic delay of 1. In practice, the [0, 2, 2, 2, 2, 2, 2, 2] pattern "
            "yields a practical latency of 240ms, providing a suitable balance between speech quality and responsiveness."
        ),
        start_page=25,
        end_page=26,
        page_numbers=[25, 26],
        token_count=80,
        char_count=380,
        chunk_index=36,
        config_name="B",
    )


@pytest.fixture
def synthetic_retrieval_tool(moshi_chunk):
    """Build an in-memory RetrievalTool with synthetic chunks for pipeline serving tests."""
    moshi_page2 = Chunk(
        chunk_id="2410.00037v1_B_0002",
        paper_id="2410.00037v1",
        paper_title="Moshi: A Speech-Text Foundation Model for Real-Time Dialogue",
        text=(
            "Moshi is a speech-text foundation model for real-time dialogue that operates with a "
            "theoretical end-to-end latency of 160 ms and practical latency of 240 ms using the "
            "Mimi neural audio codec at 12.5 Hz with an 8-timestep delay pattern."
        ),
        start_page=2,
        end_page=2,
        page_numbers=[2],
        token_count=45,
        char_count=240,
        chunk_index=2,
        config_name="B",
    )
    distractors = [
        Chunk(
            chunk_id=f"syn_other_B_{i:04d}",
            paper_id=f"syn_other_{i}",
            paper_title=f"Synthetic Other Paper {i}",
            text=f"Distinct topic {i} covering convolutional kernels, optimizer warmup, and byte-level tokenization.",
            start_page=1,
            end_page=1,
            page_numbers=[1],
            token_count=14,
            char_count=96,
            chunk_index=i,
            config_name="B",
        )
        for i in range(1, 30)
    ]
    index = BM25Index(config=RetrievalConfig(name="B", chunk_size_tokens=512, overlap_tokens=64))
    index.build([moshi_page2, moshi_chunk, *distractors])
    return RetrievalTool(index=index)


def test_claim_to_evidence_supported_and_unsupported(moshi_chunk):
    """Verify that CitationValidator verifies supported claims and rejects fabricated claims."""
    validator = CitationValidator()
    chunks = [moshi_chunk]

    # 1. Supported Claim with verified metrics (160ms, 240ms)
    supported_text = (
        "Moshi achieves a theoretical latency of 160ms and a practical latency of 240ms "
        "[Moshi: A Speech-Text Foundation Model for Real-Time Dialogue, Pages 25-26]."
    )
    res_sup = validator.validate(supported_text, chunks)
    assert res_sup.is_valid is True
    assert res_sup.supported_claims_count >= 1
    assert res_sup.unsupported_claims_count == 0
    assert res_sup.grounding_ratio == 1.0

    # 2. Fabricated Claim with unsupported metric (999ms)
    fabricated_metric_text = (
        "Moshi achieves an unprecedented latency of 999ms and 45.8 BLEU "
        "[Moshi: A Speech-Text Foundation Model for Real-Time Dialogue, Pages 25-26]."
    )
    res_fab = validator.validate(fabricated_metric_text, chunks)
    assert res_fab.is_valid is False
    assert res_fab.unsupported_claims_count >= 1
    assert any("Unsupported metrics" in err for err in res_fab.validation_errors)

    # 3. Fabricated Claim with low lexical overlap
    unrelated_text = (
        "Quantum superposition enables adiabatic annealing algorithms for combinatorial graph partitioning "
        "[Moshi: A Speech-Text Foundation Model for Real-Time Dialogue, Pages 25-26]."
    )
    res_unrelated = validator.validate(unrelated_text, chunks)
    assert res_unrelated.is_valid is False
    assert res_unrelated.unsupported_claims_count >= 1


def test_concurrency_runner_bounded_queue_and_semaphore():
    """Verify ConcurrencyBenchmarkRunner executes requests respecting concurrency limits."""
    async def _test():
        sim_provider = SimulatedServingProvider(base_latency_s=0.01, latency_jitter_s=0.005)
        mock_retrieval = MagicMock()
        mock_retrieval.retrieve.return_value = RetrievalToolResult(
            query="test",
            top_k=1,
            results=[],
            latency_ms=1.0,
            total_found=0,
            top_score=0.0,
        )
        pipeline = AgenticRAGPipeline(retrieval_tool=mock_retrieval, provider=sim_provider)

        runner = ConcurrencyBenchmarkRunner(pipeline=pipeline, concurrency_level=2, max_queue_size=10)
        queries = ["query_1", "query_2", "query_3", "query_4"]
        res = await runner.run_benchmark(queries=queries)

        assert res.concurrency_level == 2
        assert res.total_requests == 4
        assert res.successful_requests == 4
        assert res.failed_requests == 0
        assert res.throughput_rps > 0
        assert res.latency.count == 4

    asyncio.run(_test())


def test_fault_injection_auth_error_fails_immediately(synthetic_retrieval_tool):
    """Verify HTTP 401 fails immediately with 0 retries."""
    async def _test():
        sim_provider = SimulatedServingProvider()
        sim_provider.set_fault("HTTP_401", count=1)
        pipeline = AgenticRAGPipeline(retrieval_tool=synthetic_retrieval_tool, provider=sim_provider)

        with pytest.raises(AuthenticationError):
            await pipeline.run("What is the theoretical and practical latency of the Moshi speech-text dialogue model?")

        assert sim_provider.call_count == 1
        assert sim_provider.retries_observed == 0

    asyncio.run(_test())


def test_fault_injection_rate_limit_retry_after_recovery(synthetic_retrieval_tool):
    """Verify HTTP 429 parses Retry-After and recovers."""
    async def _test():
        sim_provider = SimulatedServingProvider()
        sim_provider.set_fault("HTTP_429", count=1, retry_after="0.01")
        pipeline = AgenticRAGPipeline(retrieval_tool=synthetic_retrieval_tool, provider=sim_provider)

        res = await pipeline.run("What is the theoretical and practical latency of the Moshi speech-text dialogue model?")
        assert res.telemetry.retry_count == 1
        assert sim_provider.call_count == 2

    asyncio.run(_test())


def test_request_cancellation_aborts_cleanly(synthetic_retrieval_tool):
    """Verify request cancellation raises CancelledError without leaving dangling state."""
    async def _test():
        sim_provider = SimulatedServingProvider(base_latency_s=2.0)
        pipeline = AgenticRAGPipeline(retrieval_tool=synthetic_retrieval_tool, provider=sim_provider)

        task = asyncio.create_task(
            pipeline.run("What is the theoretical and practical latency of the Moshi speech-text dialogue model?")
        )
        await asyncio.sleep(0.01)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_test())


def test_latency_summary_calculations():
    """Verify calculate_latency_summary computes accurate percentiles."""
    values = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
    summary = calculate_latency_summary(values)

    assert summary.count == 10
    assert summary.min_ms == 10.0
    assert summary.max_ms == 100.0
    assert summary.median_ms == 55.0
    assert summary.p90_ms == 90.0
    assert summary.p95_ms == 100.0


def test_standin_streaming_and_ttft():
    """Verify stand-in provider streaming yields genuine chunks and captures TTFT."""
    async def _test():
        sim_provider = SimulatedServingProvider(
            ttft_mean_s=0.02,
            ttft_jitter_s=0.005,
            inter_token_delay_s=0.001,
            random_seed=42,
        )

        chunks = []
        async for chunk in sim_provider.stream([{"role": "user", "content": "What is Moshi?"}]):
            chunks.append(chunk)

        assert len(chunks) > 1
        assert chunks[0].chunk_index == 1
        assert chunks[0].latency_from_start_ms is not None
        assert chunks[0].latency_from_start_ms > 0
        assert chunks[-1].is_final is True
        assert chunks[-1].finish_reason == "stop"

    asyncio.run(_test())


def test_standin_daily_budget_exhaustion():
    """Verify daily token budget exhaustion raises RateLimitError with daily retry delay."""
    async def _test():
        sim_provider = SimulatedServingProvider(
            prompt_tokens_mean=1000,
            completion_tokens_mean=500,
            daily_token_budget=2000,  # Only allows 1 call of ~1500 tokens
            retry_policy=None,
        )

        # First call succeeds (1500 tokens)
        resp1 = await sim_provider.complete([{"role": "user", "content": "Hi"}])
        assert resp1.total_tokens > 0

        # Second call exceeds 2000 budget -> RateLimitError
        with pytest.raises(RateLimitError) as exc_info:
            await sim_provider.complete([{"role": "user", "content": "Hi again"}])

        assert "Daily token budget exhausted" in str(exc_info.value)

    asyncio.run(_test())


def test_standin_tpm_rate_limiting():
    """Verify tokens-per-minute (TPM) limit triggers RateLimitError."""
    async def _test():
        sim_provider = SimulatedServingProvider(
            prompt_tokens_mean=2000,
            completion_tokens_mean=500,
            tpm_limit=3000,  # Allows 1 call of 2500 tokens, 2nd call reaches 5000 > 3000
            retry_policy=None,
        )

        await sim_provider.complete([{"role": "user", "content": "Query 1"}])

        with pytest.raises(RateLimitError) as exc_info:
            await sim_provider.complete([{"role": "user", "content": "Query 2"}])

        assert "Rate limit reached on tokens per minute" in str(exc_info.value)

    asyncio.run(_test())


def test_orchestrator_run_stream(synthetic_retrieval_tool):
    """Verify orchestrator run_stream yields chunks and final PipelineResult with first_token_ms."""
    async def _test():
        sim_provider = SimulatedServingProvider(
            ttft_mean_s=0.01,
            ttft_jitter_s=0.002,
            inter_token_delay_s=0.001,
            random_seed=42,
        )
        pipeline = AgenticRAGPipeline(retrieval_tool=synthetic_retrieval_tool, provider=sim_provider)

        chunks = []
        final_result = None
        async for chunk, result in pipeline.run_stream(
            "What is the theoretical and practical latency of the Moshi speech-text dialogue model?"
        ):
            chunks.append(chunk)
            if result is not None:
                final_result = result

        assert len(chunks) > 1
        assert final_result is not None
        assert final_result.telemetry.first_token_ms is not None
        assert final_result.telemetry.first_token_ms > 0
        assert final_result.telemetry.total_latency_ms >= final_result.telemetry.first_token_ms
        assert final_result.validation.is_valid is True

    asyncio.run(_test())
