"""Data models for LLM provider requests, responses, and streaming."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TokenUsage(BaseModel):
    """Token consumption metrics for an LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LLMResponse(BaseModel):
    """Structured response from the LLM provider with operational telemetry."""

    content: str
    model: str
    usage: TokenUsage
    latency_ms: float
    first_token_ms: Optional[float] = None
    finish_reason: str = "stop"
    request_id: Optional[str] = None
    retry_count: int = 0
    headers: Dict[str, str] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def prompt_tokens(self) -> int:
        return self.usage.prompt_tokens

    @property
    def completion_tokens(self) -> int:
        return self.usage.completion_tokens

    @property
    def total_tokens(self) -> int:
        return self.usage.total_tokens


class StreamChunk(BaseModel):
    """Discrete chunk yielded during streaming completion."""

    delta: str
    is_final: bool = False
    finish_reason: Optional[str] = None
    usage: Optional[TokenUsage] = None
    chunk_index: int = 0
    latency_from_start_ms: Optional[float] = None

