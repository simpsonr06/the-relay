"""Data models for serving simulation, benchmarking, and reliability testing."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class LatencySummary(BaseModel):
    """Statistical summary of latencies in milliseconds."""

    count: int
    mean_ms: float
    median_ms: float  # p50
    p90_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float


class BenchmarkRequestResult(BaseModel):
    """Result for an individual request in a benchmark run."""

    request_id: str
    query: str
    scenario: str = "default"
    source: str = "stand-in"  # "real" or "stand-in"
    start_time: str = ""
    is_warmup: bool = False
    is_refusal: bool = False
    status: str = "ok"  # "ok", "rate_limited", "timeout", "error"
    error_message: Optional[str] = None
    queue_wait_ms: float = 0.0
    first_token_ms: Optional[float] = None
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    retries: int = 0
    peak_queue_length: int = 0
    retrieval_setting: str = "config_B_k5_norerank"
    answer_grade: str = "correct"  # "correct", "wrong", "refused_correctly", "refused_wrongly"


class BaselineBenchmarkResult(BaseModel):
    """Complete results from Experiment A: Baseline Serving Benchmark."""

    mode: str  # "calibrated_simulation" or "live_provider"
    warmup_requests_count: int
    measured_requests_count: int
    total_duration_s: float
    throughput_rps: float
    retrieval_latency: LatencySummary
    generation_latency: LatencySummary
    total_latency: LatencySummary
    token_usage: Dict[str, Any]
    real_provider_comparison: Optional[Dict[str, Any]] = None
    detailed_requests: List[BenchmarkRequestResult] = Field(default_factory=list)


class ConcurrencyBenchmarkResult(BaseModel):
    """Results for a single concurrency level in Experiment B."""

    concurrency_level: int
    total_requests: int
    successful_requests: int
    failed_requests: int
    rate_limited_requests: int
    peak_queue_length: int = 0
    duration_s: float
    throughput_rps: float
    latency: LatencySummary
    queue_wait_latency: LatencySummary
    total_prompt_tokens: int
    total_completion_tokens: int


class FaultInjectionResult(BaseModel):
    """Outcome of an individual fault injection scenario in Experiment C."""

    scenario_name: str
    fault_type: str
    expected_outcome: str
    actual_outcome: str
    success: bool
    retries_observed: int
    latency_ms: float
    details: Dict[str, Any] = Field(default_factory=dict)

