"""Data models and telemetry schemas for the Agentic RAG pipeline."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.retrieval.models import Chunk


class PipelineStage(str, Enum):
    """Explicit lifecycle stages of the agentic question-answering workflow."""

    QUERY_ANALYSIS = "query_analysis"
    RETRIEVAL = "retrieval"
    EVIDENCE_ASSESSMENT = "evidence_assessment"
    ANSWER_GENERATION = "answer_generation"
    CITATION_VALIDATION = "citation_validation"


class StageTrace(BaseModel):
    """Telemetry trace for a single pipeline execution stage."""

    stage: PipelineStage
    latency_ms: float
    status: str = "success"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    """Parsed citation extracted from the LLM's generated response."""

    raw_text: str
    paper_reference: str
    page_reference: str
    matched_paper_id: Optional[str] = None
    matched_page_numbers: List[int] = Field(default_factory=list)
    is_valid: bool = False
    validation_note: str = ""


class FactualClaim(BaseModel):
    """Extracted substantive factual claim and its verification status."""

    statement: str
    extracted_metrics: List[str] = Field(default_factory=list)
    associated_citation: Optional[str] = None
    is_supported: bool = True
    support_score: float = 1.0
    matched_chunk_id: Optional[str] = None
    paper_id: Optional[str] = None
    page_numbers: List[int] = Field(default_factory=list)
    verification_reason: str = ""


class ValidationResult(BaseModel):
    """Outcome of citation and factual grounding verification."""

    is_valid: bool = True
    citations_found: List[Citation] = Field(default_factory=list)
    valid_count: int = 0
    invalid_count: int = 0
    claims: List[FactualClaim] = Field(default_factory=list)
    supported_claims_count: int = 0
    unsupported_claims_count: int = 0
    grounding_ratio: float = 1.0
    validation_errors: List[str] = Field(default_factory=list)


class SufficiencyAssessment(BaseModel):
    """Evaluation of whether retrieved evidence supports answering the query."""

    is_sufficient: bool
    top_score: float
    lexical_overlap_ratio: float
    matched_keywords: List[str]
    missing_keywords: List[str]
    confidence_score: float
    refinement_suggested: bool = False
    suggested_query: Optional[str] = None
    rationale: str


class PipelineTelemetry(BaseModel):
    """Observability telemetry capturing end-to-end execution metrics."""

    total_latency_ms: float
    stage_latencies_ms: Dict[str, float]
    retrieval_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    first_token_ms: Optional[float] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    retry_count: int = 0
    retrieval_attempts: int = 1
    retrieved_chunks_count: int = 0
    model_id: str = ""
    is_refusal: bool = False
    validation_passed: bool = True


class PipelineResult(BaseModel):
    """Complete output package containing answer, citations, provenance, and telemetry."""

    query: str
    answer: str
    is_refusal: bool = False
    refusal_reason: Optional[str] = None
    retrieved_chunks: List[Chunk] = Field(default_factory=list)
    validation: ValidationResult
    telemetry: PipelineTelemetry
    traces: List[StageTrace] = Field(default_factory=list)

    def to_json_dict(self) -> Dict[str, Any]:
        """Serialize pipeline result to clean dictionary for observability logging."""
        return self.model_dump()

