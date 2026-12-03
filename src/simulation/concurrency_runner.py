"""Concurrency runner and benchmark orchestration engine."""

from __future__ import annotations

import asyncio
import statistics
import time
from typing import Any, Dict, List, Optional
import psutil

from src.pipeline.models import PipelineResult
from src.pipeline.orchestrator import AgenticRAGPipeline
from src.simulation.models import (
    BenchmarkRequestResult,
    ConcurrencyBenchmarkResult,
    LatencySummary,
)


def calculate_latency_summary(latencies_ms: List[float]) -> LatencySummary:
    """Compute mean, median (p50), p90, p95, p99, min, max from latency values."""
    if not latencies_ms:
        return LatencySummary(
            count=0,
            mean_ms=0.0,
            median_ms=0.0,
            p90_ms=0.0,
            p95_ms=0.0,
            p99_ms=0.0,
            min_ms=0.0,
            max_ms=0.0,
        )

    s = sorted(latencies_ms)
    n = len(s)

    def p(pct: float) -> float:
        idx = min(n - 1, max(0, int(round((pct / 100.0) * n)) - 1))
        return s[idx]

    return LatencySummary(
        count=n,
        mean_ms=round(statistics.mean(s), 2),
        median_ms=round(statistics.median(s), 2),
        p90_ms=round(p(90), 2),
        p95_ms=round(p(95), 2),
        p99_ms=round(p(99), 2),
        min_ms=round(min(s), 2),
        max_ms=round(max(s), 2),
    )


class ConcurrencyBenchmarkRunner:
    """Manages bounded request queues, worker concurrency pools, and performance metrics."""

    def __init__(
        self,
        pipeline: AgenticRAGPipeline,
        concurrency_level: int = 1,
        max_queue_size: int = 100,
    ) -> None:
        self.pipeline = pipeline
        self.concurrency_level = concurrency_level
        self.semaphore = asyncio.Semaphore(concurrency_level)
        self.queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=max_queue_size)
        self.results: List[BenchmarkRequestResult] = []
        self.peak_queue_length: int = 0

    async def _worker(self) -> None:
        """Worker task processing requests from the bounded queue."""
        while True:
            item = await self.queue.get()
            if item is None:
                self.queue.task_done()
                break

            req_id = item["req_id"]
            query = item["query"]
            is_warmup = item.get("is_warmup", False)
            scenario = item.get("scenario", "default")
            source = item.get("source", "stand-in")
            retrieval_setting = item.get("retrieval_setting", "config_B_k5_norerank")
            expected_answerable = item.get("expected_answerable", True)
            enqueue_time = item["enqueue_time"]
            start_time_iso = item.get("start_time", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

            async with self.semaphore:
                start_work_time = time.perf_counter()
                queue_wait_ms = (start_work_time - enqueue_time) * 1000.0

                try:
                    res: Optional[PipelineResult] = None
                    async for chunk, maybe_res in self.pipeline.run_stream(query=query):
                        if maybe_res is not None:
                            res = maybe_res

                    assert res is not None, "Pipeline stream did not return final result"
                    total_lat = res.telemetry.total_latency_ms
                    ret_lat = res.telemetry.retrieval_latency_ms
                    gen_lat = res.telemetry.llm_latency_ms
                    first_tok_ms = res.telemetry.first_token_ms if not res.is_refusal else None

                    # Determine answer_grade classification
                    if res.is_refusal:
                        grade = "refused_correctly" if not expected_answerable else "refused_wrongly"
                    else:
                        grade = "correct" if res.validation.is_valid else "wrong"

                    self.results.append(
                        BenchmarkRequestResult(
                            request_id=req_id,
                            query=query,
                            scenario=scenario,
                            source=source,
                            start_time=start_time_iso,
                            is_warmup=is_warmup,
                            is_refusal=res.is_refusal,
                            status="ok",
                            queue_wait_ms=round(queue_wait_ms, 2),
                            first_token_ms=round(first_tok_ms, 2) if first_tok_ms is not None else None,
                            retrieval_latency_ms=ret_lat,
                            generation_latency_ms=gen_lat,
                            total_latency_ms=total_lat,
                            prompt_tokens=res.telemetry.prompt_tokens,
                            completion_tokens=res.telemetry.completion_tokens,
                            total_tokens=res.telemetry.total_tokens,
                            retries=res.telemetry.retry_count,
                            peak_queue_length=self.peak_queue_length,
                            retrieval_setting=retrieval_setting,
                            answer_grade=grade,
                        )
                    )
                except Exception as exc:
                    tot = (time.perf_counter() - start_work_time) * 1000.0
                    exc_str = str(exc).lower()
                    if "rate" in exc_str or "budget" in exc_str:
                        status = "rate_limited"
                    elif "timeout" in exc_str:
                        status = "timeout"
                    else:
                        status = "error"

                    grade = "refused_correctly" if not expected_answerable and status == "rate_limited" else "wrong"
                    per_req_retries = getattr(exc, "attempt_count", 0)

                    self.results.append(
                        BenchmarkRequestResult(
                            request_id=req_id,
                            query=query,
                            scenario=scenario,
                            source=source,
                            start_time=start_time_iso,
                            is_warmup=is_warmup,
                            status=status,
                            error_message=str(exc),
                            queue_wait_ms=round(queue_wait_ms, 2),
                            total_latency_ms=round(tot, 2),
                            first_token_ms=None,
                            prompt_tokens=0,
                            completion_tokens=0,
                            total_tokens=0,
                            retries=per_req_retries,
                            peak_queue_length=self.peak_queue_length,
                            retrieval_setting=retrieval_setting,
                            answer_grade=grade,
                        )
                    )
                finally:
                    self.queue.task_done()

    async def run_benchmark(
        self,
        queries: List[str],
        warmup_queries: Optional[List[str]] = None,
        scenario: str = "default",
        source: str = "stand-in",
        retrieval_setting: str = "config_B_k5_norerank",
        queries_meta: Optional[List[Dict[str, Any]]] = None,
        arrival_interval_s: Optional[float] = None,
    ) -> ConcurrencyBenchmarkResult:
        """Execute benchmark with bounded queue, worker pool, and optional arrival pacing."""
        self.results.clear()
        self.peak_queue_length = 0

        # Start workers
        workers = [
            asyncio.create_task(self._worker())
            for _ in range(self.concurrency_level)
        ]

        # Enqueue warmup requests if provided
        if warmup_queries:
            for i, q in enumerate(warmup_queries):
                await self.queue.put({
                    "req_id": f"warmup_{i+1}",
                    "query": q,
                    "is_warmup": True,
                    "scenario": scenario,
                    "source": source,
                    "retrieval_setting": retrieval_setting,
                    "expected_answerable": True,
                    "enqueue_time": time.perf_counter(),
                    "start_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                })
                self.peak_queue_length = max(self.peak_queue_length, self.queue.qsize())

        # Enqueue measured requests with unique IDs and optional pacing
        t_bench_start = time.perf_counter()
        for i, q in enumerate(queries):
            meta = queries_meta[i] if (queries_meta and i < len(queries_meta)) else {}
            raw_id = meta.get("req_id", f"req_{i+1}")
            req_id = raw_id if raw_id.startswith(f"{scenario}_") else f"{scenario}_{raw_id}"
            exp_ans = meta.get("expected_answerable", True)

            await self.queue.put({
                "req_id": req_id,
                "query": q,
                "is_warmup": False,
                "scenario": scenario,
                "source": source,
                "retrieval_setting": retrieval_setting,
                "expected_answerable": exp_ans,
                "enqueue_time": time.perf_counter(),
                "start_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })
            # Track peak queue length as the maximum number of waiting requests buffered
            self.peak_queue_length = max(self.peak_queue_length, self.queue.qsize())

            if arrival_interval_s is not None and arrival_interval_s > 0:
                await asyncio.sleep(arrival_interval_s)

        # Wait for all queued items to finish
        await self.queue.join()

        # Stop workers
        for _ in range(self.concurrency_level):
            await self.queue.put(None)
        await asyncio.gather(*workers)

        t_bench_end = time.perf_counter()
        total_duration_s = max(0.001, t_bench_end - t_bench_start)

        # Filter out warmup results for metrics
        measured_results = [r for r in self.results if not r.is_warmup]
        successful = [r for r in measured_results if r.status in ("success", "ok")]
        failed = [r for r in measured_results if r.status in ("failed", "error")]
        rate_limited = [r for r in measured_results if r.status == "rate_limited"]

        total_latencies = [r.total_latency_ms for r in successful]
        queue_latencies = [r.queue_wait_ms for r in measured_results]

        lat_summary = calculate_latency_summary(total_latencies)
        q_summary = calculate_latency_summary(queue_latencies)

        throughput = len(measured_results) / total_duration_s

        total_prompt = sum(r.prompt_tokens for r in successful)
        total_completion = sum(r.completion_tokens for r in successful)

        return ConcurrencyBenchmarkResult(
            concurrency_level=self.concurrency_level,
            total_requests=len(measured_results),
            successful_requests=len(successful),
            failed_requests=len(failed),
            rate_limited_requests=len(rate_limited),
            duration_s=round(total_duration_s, 3),
            throughput_rps=round(throughput, 2),
            latency=lat_summary,
            queue_wait_latency=q_summary,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
            peak_queue_length=self.peak_queue_length,
        )

