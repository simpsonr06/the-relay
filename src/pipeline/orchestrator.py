"""Main Agentic RAG Orchestration Pipeline coordinating all 5 stages."""

from __future__ import annotations

import logging
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from src.pipeline.analyzer import QueryAnalyzer
from src.pipeline.assessor import EvidenceAssessor
from src.pipeline.models import (
    PipelineResult,
    PipelineStage,
    PipelineTelemetry,
    StageTrace,
    ValidationResult,
)
from src.pipeline.prompts import (
    RAG_SYSTEM_PROMPT,
    RAG_USER_PROMPT_TEMPLATE,
    format_refusal_response,
)
from src.pipeline.validator import CitationValidator
from src.providers.groq_client import GroqProvider
from src.providers.models import StreamChunk
from src.retrieval.tool import RetrievalTool, RetrievalToolResult

logger = logging.getLogger(__name__)


class AgenticRAGPipeline:
    """Five-stage agentic RAG orchestrator with bounded refinement and citation validation."""

    @staticmethod
    def is_llm_refusal_text(text: str) -> bool:
        """Check if LLM emitted an explicit grounded refusal response."""
        refusal_indicators = [
            "do not contain any information",
            "does not contain any information",
            "cannot answer this question based on the provided",
            "cannot give a technically rigorous answer based on the supplied",
            "not mentioned in the provided",
            "supplied excerpts do not contain",
            "excerpts supplied in the research-paper context do not contain",
            "provided excerpts do not contain",
            "provided evidence does not contain",
            "no information about",
            "cannot provide a percentage based on the provided evidence",
            "i cannot answer this question based on the provided research library",
        ]
        text_lower = text.lower()
        return any(ind in text_lower for ind in refusal_indicators)

    def __init__(
        self,
        retrieval_tool: Optional[RetrievalTool] = None,
        provider: Optional[GroqProvider] = None,
        query_analyzer: Optional[QueryAnalyzer] = None,
        evidence_assessor: Optional[EvidenceAssessor] = None,
        citation_validator: Optional[CitationValidator] = None,
        max_retrieval_attempts: int = 2,
    ) -> None:
        self.retrieval_tool = retrieval_tool or RetrievalTool()
        self.provider = provider or GroqProvider()
        self.analyzer = query_analyzer or QueryAnalyzer()
        self.assessor = evidence_assessor or EvidenceAssessor()
        self.validator = citation_validator or CitationValidator()
        self.max_retrieval_attempts = max_retrieval_attempts

    async def run(self, query: str, top_k: int = 4) -> PipelineResult:
        """Execute the end-to-end 5-stage agentic pipeline asynchronously."""
        return await self._run_pipeline(query=query, top_k=top_k, is_async=True)

    async def run_stream(
        self, query: str, top_k: int = 4
    ) -> AsyncIterator[Tuple[StreamChunk, Optional[PipelineResult]]]:
        """Execute the 5-stage pipeline with incremental token streaming and TTFT capture."""
        t_pipeline_start = time.perf_counter()
        traces: List[StageTrace] = []
        stage_latencies: Dict[str, float] = {}

        # STAGE 1: QUERY ANALYSIS
        t0 = time.perf_counter()
        analysis = self.analyzer.analyze(query)
        lat_analysis = (time.perf_counter() - t0) * 1000.0
        stage_latencies[PipelineStage.QUERY_ANALYSIS.value] = round(lat_analysis, 2)
        traces.append(
            StageTrace(
                stage=PipelineStage.QUERY_ANALYSIS,
                latency_ms=round(lat_analysis, 2),
                metadata={
                    "keywords": analysis.extracted_keywords,
                    "question_type": analysis.question_type,
                    "primary_query": analysis.primary_search_query,
                },
            )
        )

        # STAGE 2: RETRIEVAL & BOUNDED REFINEMENT LOOP (STAGE 3)
        active_search_query = analysis.primary_search_query
        retrieval_attempts = 0
        total_retrieval_latency = 0.0
        retrieval_result: Optional[RetrievalToolResult] = None
        assessment = None

        while retrieval_attempts < self.max_retrieval_attempts:
            retrieval_attempts += 1
            t_ret = time.perf_counter()
            retrieval_result = self.retrieval_tool.retrieve(query=active_search_query, top_k=top_k)
            lat_ret = (time.perf_counter() - t_ret) * 1000.0
            total_retrieval_latency += lat_ret

            assessment = self.assessor.assess(
                query_keywords=analysis.extracted_keywords,
                retrieval_result=retrieval_result,
                attempt=retrieval_attempts,
                refined_query=f"{query} architecture methodology results",
            )

            traces.append(
                StageTrace(
                    stage=PipelineStage.RETRIEVAL,
                    latency_ms=round(lat_ret, 2),
                    metadata={
                        "attempt": retrieval_attempts,
                        "query_used": active_search_query,
                        "results_count": len(retrieval_result.results),
                        "top_score": retrieval_result.top_score,
                    },
                )
            )

            traces.append(
                StageTrace(
                    stage=PipelineStage.EVIDENCE_ASSESSMENT,
                    latency_ms=round((time.perf_counter() - t_ret) * 1000.0 - lat_ret, 2),
                    metadata={
                        "is_sufficient": assessment.is_sufficient,
                        "top_score": assessment.top_score,
                        "lexical_overlap": assessment.lexical_overlap_ratio,
                        "refinement_suggested": assessment.refinement_suggested,
                    },
                )
            )

            if assessment.is_sufficient:
                break

            if assessment.refinement_suggested and assessment.suggested_query:
                active_search_query = assessment.suggested_query
            else:
                break

        stage_latencies[PipelineStage.RETRIEVAL.value] = round(total_retrieval_latency, 2)

        # STAGE 4: LLM ANSWER GENERATION OR REFUSAL
        t_llm = time.perf_counter()
        is_refusal = not assessment.is_sufficient if assessment else True
        refusal_reason: Optional[str] = None
        answer_text = ""
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        llm_model = getattr(self.provider, "default_model", "openai/gpt-oss-20b")
        retry_count = 0
        first_tok_ms: Optional[float] = None
        chunk_count = 0

        if is_refusal:
            refusal_reason = assessment.rationale if assessment else "Insufficient evidence."
            missing_kw = assessment.missing_keywords if assessment else analysis.extracted_keywords
            answer_text = format_refusal_response(query, missing_kw)
            lat_llm = (time.perf_counter() - t_llm) * 1000.0
            stage_latencies[PipelineStage.ANSWER_GENERATION.value] = round(lat_llm, 2)

            traces.append(
                StageTrace(
                    stage=PipelineStage.ANSWER_GENERATION,
                    latency_ms=round(lat_llm, 2),
                    metadata={"is_refusal": True, "reason": refusal_reason},
                )
            )
            yield StreamChunk(delta=answer_text, is_final=True, finish_reason="stop", chunk_index=1), None

        else:
            assert retrieval_result is not None
            evidence_block = retrieval_result.format_evidence_block(max_chunks=top_k)
            user_prompt = RAG_USER_PROMPT_TEMPLATE.format(
                evidence_block=evidence_block,
                question=query,
            )

            messages = [
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]

            t_stream_start = time.perf_counter()
            collected_pieces = []

            async for stream_chunk in self.provider.stream(
                messages=messages,
                temperature=0.1,
                max_tokens=800,
            ):
                chunk_count += 1
                if chunk_count == 1:
                    first_tok_ms = (time.perf_counter() - t_pipeline_start) * 1000.0

                collected_pieces.append(stream_chunk.delta)
                yield stream_chunk, None

            answer_text = "".join(collected_pieces).strip()
            if self.is_llm_refusal_text(answer_text):
                is_refusal = True
                refusal_reason = "LLM identified evidence as insufficient to address query."
                first_tok_ms = None

            prompt_tokens = getattr(self.provider, "prompt_tokens_mean", 2450)
            completion_tokens = len(answer_text.split())
            total_tokens = prompt_tokens + completion_tokens

            lat_llm = (time.perf_counter() - t_llm) * 1000.0
            stage_latencies[PipelineStage.ANSWER_GENERATION.value] = round(lat_llm, 2)

            traces.append(
                StageTrace(
                    stage=PipelineStage.ANSWER_GENERATION,
                    latency_ms=round(lat_llm, 2),
                    metadata={
                        "is_refusal": False,
                        "model": llm_model,
                        "first_token_ms": round(first_tok_ms, 2) if first_tok_ms else None,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                    },
                )
            )

        # STAGE 5: CITATION & RESPONSE VALIDATION
        t_val = time.perf_counter()
        retrieved_chunks = [r.chunk for r in retrieval_result.results] if retrieval_result else []
        validation_result = self.validator.validate(
            answer_text=answer_text,
            retrieved_chunks=retrieved_chunks,
            is_refusal=is_refusal,
        )
        lat_val = (time.perf_counter() - t_val) * 1000.0
        stage_latencies[PipelineStage.CITATION_VALIDATION.value] = round(lat_val, 2)

        traces.append(
            StageTrace(
                stage=PipelineStage.CITATION_VALIDATION,
                latency_ms=round(lat_val, 2),
                status="success" if validation_result.is_valid else "warning",
                metadata={
                    "is_valid": validation_result.is_valid,
                    "valid_count": validation_result.valid_count,
                    "invalid_count": validation_result.invalid_count,
                    "errors": validation_result.validation_errors,
                },
            )
        )

        total_latency = (time.perf_counter() - t_pipeline_start) * 1000.0

        telemetry = PipelineTelemetry(
            total_latency_ms=round(total_latency, 2),
            stage_latencies_ms=stage_latencies,
            retrieval_latency_ms=round(total_retrieval_latency, 2),
            llm_latency_ms=round(lat_llm, 2),
            first_token_ms=round(first_tok_ms, 2) if (first_tok_ms is not None and not is_refusal) else None,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            retry_count=retry_count,
            retrieval_attempts=retrieval_attempts,
            retrieved_chunks_count=len(retrieved_chunks),
            model_id=llm_model,
            is_refusal=is_refusal,
            validation_passed=validation_result.is_valid,
        )

        final_result = PipelineResult(
            query=query,
            answer=answer_text,
            is_refusal=is_refusal,
            refusal_reason=refusal_reason,
            retrieved_chunks=retrieved_chunks,
            validation=validation_result,
            telemetry=telemetry,
            traces=traces,
        )

        yield StreamChunk(delta="", is_final=True, finish_reason="stop", chunk_index=chunk_count + 1), final_result

    def run_sync(self, query: str, top_k: int = 4) -> PipelineResult:
        """Execute the end-to-end 5-stage agentic pipeline synchronously."""
        import asyncio
        # Run synchronous path directly without requiring event loop
        coro = self._run_pipeline(query=query, top_k=top_k, is_async=False)
        try:
            return asyncio.run(coro)
        except RuntimeError:
            # If loop already running or socket restricted
            return self._run_pipeline_sync(query=query, top_k=top_k)

    def _run_pipeline_sync(self, query: str, top_k: int = 4) -> PipelineResult:
        """Fully synchronous execution path utilizing provider.complete_sync()."""
        t_pipeline_start = time.perf_counter()
        traces: List[StageTrace] = []
        stage_latencies: Dict[str, float] = {}

        # STAGE 1: QUERY ANALYSIS
        t0 = time.perf_counter()
        analysis = self.analyzer.analyze(query)
        lat_analysis = (time.perf_counter() - t0) * 1000.0
        stage_latencies[PipelineStage.QUERY_ANALYSIS.value] = round(lat_analysis, 2)
        traces.append(
            StageTrace(
                stage=PipelineStage.QUERY_ANALYSIS,
                latency_ms=round(lat_analysis, 2),
                metadata={
                    "keywords": analysis.extracted_keywords,
                    "question_type": analysis.question_type,
                    "primary_query": analysis.primary_search_query,
                },
            )
        )

        # STAGE 2: RETRIEVAL & BOUNDED REFINEMENT LOOP (STAGE 3)
        active_search_query = analysis.primary_search_query
        retrieval_attempts = 0
        total_retrieval_latency = 0.0
        retrieval_result: Optional[RetrievalToolResult] = None
        assessment = None

        while retrieval_attempts < self.max_retrieval_attempts:
            retrieval_attempts += 1

            t_ret = time.perf_counter()
            retrieval_result = self.retrieval_tool.retrieve(query=active_search_query, top_k=top_k)
            lat_ret = (time.perf_counter() - t_ret) * 1000.0
            total_retrieval_latency += lat_ret

            traces.append(
                StageTrace(
                    stage=PipelineStage.RETRIEVAL,
                    latency_ms=round(lat_ret, 2),
                    metadata={
                        "attempt": retrieval_attempts,
                        "query_used": active_search_query,
                        "total_found": retrieval_result.total_found,
                        "top_score": retrieval_result.top_score,
                    },
                )
            )

            # STAGE 3: EVIDENCE SUFFICIENCY ASSESSMENT
            t_assess = time.perf_counter()
            assessment = self.assessor.assess(
                query_keywords=analysis.extracted_keywords,
                retrieval_result=retrieval_result,
                attempt=retrieval_attempts,
                max_attempts=self.max_retrieval_attempts,
                refined_query=analysis.refined_search_query,
            )
            lat_assess = (time.perf_counter() - t_assess) * 1000.0
            stage_latencies[PipelineStage.EVIDENCE_ASSESSMENT.value] = round(lat_assess, 2)

            traces.append(
                StageTrace(
                    stage=PipelineStage.EVIDENCE_ASSESSMENT,
                    latency_ms=round(lat_assess, 2),
                    metadata={
                        "attempt": retrieval_attempts,
                        "is_sufficient": assessment.is_sufficient,
                        "top_score": assessment.top_score,
                        "lexical_overlap": assessment.lexical_overlap_ratio,
                        "refinement_suggested": assessment.refinement_suggested,
                    },
                )
            )

            if assessment.is_sufficient:
                break

            if assessment.refinement_suggested and assessment.suggested_query:
                active_search_query = assessment.suggested_query
            else:
                break

        stage_latencies[PipelineStage.RETRIEVAL.value] = round(total_retrieval_latency, 2)

        # STAGE 4: LLM ANSWER GENERATION OR REFUSAL
        t_llm = time.perf_counter()
        is_refusal = not assessment.is_sufficient if assessment else True
        refusal_reason: Optional[str] = None
        answer_text = ""
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        llm_model = getattr(self.provider, "default_model", "openai/gpt-oss-20b")
        retry_count = 0

        if is_refusal:
            refusal_reason = assessment.rationale if assessment else "Insufficient evidence."
            missing_kw = assessment.missing_keywords if assessment else analysis.extracted_keywords
            answer_text = format_refusal_response(query, missing_kw)
            lat_llm = (time.perf_counter() - t_llm) * 1000.0
            stage_latencies[PipelineStage.ANSWER_GENERATION.value] = round(lat_llm, 2)

            traces.append(
                StageTrace(
                    stage=PipelineStage.ANSWER_GENERATION,
                    latency_ms=round(lat_llm, 2),
                    metadata={
                        "is_refusal": True,
                        "reason": refusal_reason,
                    },
                )
            )
        else:
            assert retrieval_result is not None
            evidence_block = retrieval_result.format_evidence_block(max_chunks=top_k)
            user_prompt = RAG_USER_PROMPT_TEMPLATE.format(
                evidence_block=evidence_block,
                question=query,
            )

            messages = [
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]

            # Use synchronous complete
            if hasattr(self.provider, "complete_sync"):
                llm_resp = self.provider.complete_sync(
                    messages=messages,
                    temperature=0.1,
                    max_tokens=800,
                )
            else:
                # If provider is mock with complete
                import asyncio
                llm_resp = asyncio.run(self.provider.complete(messages=messages, temperature=0.1, max_tokens=800))

            answer_text = llm_resp.content.strip()
            if self.is_llm_refusal_text(answer_text):
                is_refusal = True
                refusal_reason = "LLM identified evidence as insufficient to address query."

            prompt_tokens = llm_resp.prompt_tokens
            completion_tokens = llm_resp.completion_tokens
            total_tokens = llm_resp.total_tokens
            llm_model = llm_resp.model
            retry_count = llm_resp.retry_count

            lat_llm = (time.perf_counter() - t_llm) * 1000.0
            stage_latencies[PipelineStage.ANSWER_GENERATION.value] = round(lat_llm, 2)

            traces.append(
                StageTrace(
                    stage=PipelineStage.ANSWER_GENERATION,
                    latency_ms=round(lat_llm, 2),
                    metadata={
                        "is_refusal": False,
                        "model": llm_model,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                    },
                )
            )

        # STAGE 5: CITATION & RESPONSE VALIDATION
        t_val = time.perf_counter()
        retrieved_chunks = [r.chunk for r in retrieval_result.results] if retrieval_result else []
        validation_result = self.validator.validate(
            answer_text=answer_text,
            retrieved_chunks=retrieved_chunks,
            is_refusal=is_refusal,
        )
        lat_val = (time.perf_counter() - t_val) * 1000.0
        stage_latencies[PipelineStage.CITATION_VALIDATION.value] = round(lat_val, 2)

        traces.append(
            StageTrace(
                stage=PipelineStage.CITATION_VALIDATION,
                latency_ms=round(lat_val, 2),
                status="success" if validation_result.is_valid else "warning",
                metadata={
                    "is_valid": validation_result.is_valid,
                    "valid_count": validation_result.valid_count,
                    "invalid_count": validation_result.invalid_count,
                    "errors": validation_result.validation_errors,
                },
            )
        )

        total_latency = (time.perf_counter() - t_pipeline_start) * 1000.0
        first_tok_ms = getattr(llm_resp, "first_token_ms", None) if not is_refusal else None

        telemetry = PipelineTelemetry(
            total_latency_ms=round(total_latency, 2),
            stage_latencies_ms=stage_latencies,
            retrieval_latency_ms=round(total_retrieval_latency, 2),
            llm_latency_ms=round(lat_llm, 2),
            first_token_ms=first_tok_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            retry_count=retry_count,
            retrieval_attempts=retrieval_attempts,
            retrieved_chunks_count=len(retrieved_chunks),
            model_id=llm_model,
            is_refusal=is_refusal,
            validation_passed=validation_result.is_valid,
        )

        return PipelineResult(
            query=query,
            answer=answer_text,
            is_refusal=is_refusal,
            refusal_reason=refusal_reason,
            retrieved_chunks=retrieved_chunks,
            validation=validation_result,
            telemetry=telemetry,
            traces=traces,
        )

    async def _run_pipeline(self, query: str, top_k: int = 4, is_async: bool = True) -> PipelineResult:
        """Internal asynchronous pipeline execution."""
        t_pipeline_start = time.perf_counter()
        traces: List[StageTrace] = []
        stage_latencies: Dict[str, float] = {}

        # STAGE 1: QUERY ANALYSIS
        t0 = time.perf_counter()
        analysis = self.analyzer.analyze(query)
        lat_analysis = (time.perf_counter() - t0) * 1000.0
        stage_latencies[PipelineStage.QUERY_ANALYSIS.value] = round(lat_analysis, 2)
        traces.append(
            StageTrace(
                stage=PipelineStage.QUERY_ANALYSIS,
                latency_ms=round(lat_analysis, 2),
                metadata={
                    "keywords": analysis.extracted_keywords,
                    "question_type": analysis.question_type,
                    "primary_query": analysis.primary_search_query,
                },
            )
        )

        # STAGE 2: RETRIEVAL & BOUNDED REFINEMENT LOOP (STAGE 3)
        active_search_query = analysis.primary_search_query
        retrieval_attempts = 0
        total_retrieval_latency = 0.0
        retrieval_result: Optional[RetrievalToolResult] = None
        assessment = None

        while retrieval_attempts < self.max_retrieval_attempts:
            retrieval_attempts += 1

            t_ret = time.perf_counter()
            retrieval_result = self.retrieval_tool.retrieve(query=active_search_query, top_k=top_k)
            lat_ret = (time.perf_counter() - t_ret) * 1000.0
            total_retrieval_latency += lat_ret

            traces.append(
                StageTrace(
                    stage=PipelineStage.RETRIEVAL,
                    latency_ms=round(lat_ret, 2),
                    metadata={
                        "attempt": retrieval_attempts,
                        "query_used": active_search_query,
                        "total_found": retrieval_result.total_found,
                        "top_score": retrieval_result.top_score,
                    },
                )
            )

            # STAGE 3: EVIDENCE SUFFICIENCY ASSESSMENT
            t_assess = time.perf_counter()
            assessment = self.assessor.assess(
                query_keywords=analysis.extracted_keywords,
                retrieval_result=retrieval_result,
                attempt=retrieval_attempts,
                max_attempts=self.max_retrieval_attempts,
                refined_query=analysis.refined_search_query,
            )
            lat_assess = (time.perf_counter() - t_assess) * 1000.0
            stage_latencies[PipelineStage.EVIDENCE_ASSESSMENT.value] = round(lat_assess, 2)

            traces.append(
                StageTrace(
                    stage=PipelineStage.EVIDENCE_ASSESSMENT,
                    latency_ms=round(lat_assess, 2),
                    metadata={
                        "attempt": retrieval_attempts,
                        "is_sufficient": assessment.is_sufficient,
                        "top_score": assessment.top_score,
                        "lexical_overlap": assessment.lexical_overlap_ratio,
                        "refinement_suggested": assessment.refinement_suggested,
                    },
                )
            )

            if assessment.is_sufficient:
                break

            if assessment.refinement_suggested and assessment.suggested_query:
                active_search_query = assessment.suggested_query
            else:
                break

        stage_latencies[PipelineStage.RETRIEVAL.value] = round(total_retrieval_latency, 2)

        # STAGE 4: LLM ANSWER GENERATION OR REFUSAL
        t_llm = time.perf_counter()
        is_refusal = not assessment.is_sufficient if assessment else True
        refusal_reason: Optional[str] = None
        answer_text = ""
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        llm_model = getattr(self.provider, "default_model", "openai/gpt-oss-20b")
        retry_count = 0

        if is_refusal:
            refusal_reason = assessment.rationale if assessment else "Insufficient evidence."
            missing_kw = assessment.missing_keywords if assessment else analysis.extracted_keywords
            answer_text = format_refusal_response(query, missing_kw)
            lat_llm = (time.perf_counter() - t_llm) * 1000.0
            stage_latencies[PipelineStage.ANSWER_GENERATION.value] = round(lat_llm, 2)

            traces.append(
                StageTrace(
                    stage=PipelineStage.ANSWER_GENERATION,
                    latency_ms=round(lat_llm, 2),
                    metadata={
                        "is_refusal": True,
                        "reason": refusal_reason,
                    },
                )
            )
        else:
            assert retrieval_result is not None
            evidence_block = retrieval_result.format_evidence_block(max_chunks=top_k)
            user_prompt = RAG_USER_PROMPT_TEMPLATE.format(
                evidence_block=evidence_block,
                question=query,
            )

            messages = [
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]

            if is_async and hasattr(self.provider, "complete"):
                llm_resp = await self.provider.complete(
                    messages=messages,
                    temperature=0.1,
                    max_tokens=800,
                )
            else:
                llm_resp = self.provider.complete_sync(
                    messages=messages,
                    temperature=0.1,
                    max_tokens=800,
                )

            answer_text = llm_resp.content.strip()
            if self.is_llm_refusal_text(answer_text):
                is_refusal = True
                refusal_reason = "LLM identified evidence as insufficient to address query."

            prompt_tokens = llm_resp.prompt_tokens
            completion_tokens = llm_resp.completion_tokens
            total_tokens = llm_resp.total_tokens
            llm_model = llm_resp.model
            retry_count = llm_resp.retry_count

            lat_llm = (time.perf_counter() - t_llm) * 1000.0
            stage_latencies[PipelineStage.ANSWER_GENERATION.value] = round(lat_llm, 2)

            traces.append(
                StageTrace(
                    stage=PipelineStage.ANSWER_GENERATION,
                    latency_ms=round(lat_llm, 2),
                    metadata={
                        "is_refusal": False,
                        "model": llm_model,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                    },
                )
            )

        # STAGE 5: CITATION & RESPONSE VALIDATION
        t_val = time.perf_counter()
        retrieved_chunks = [r.chunk for r in retrieval_result.results] if retrieval_result else []
        validation_result = self.validator.validate(
            answer_text=answer_text,
            retrieved_chunks=retrieved_chunks,
            is_refusal=is_refusal,
        )
        lat_val = (time.perf_counter() - t_val) * 1000.0
        stage_latencies[PipelineStage.CITATION_VALIDATION.value] = round(lat_val, 2)

        traces.append(
            StageTrace(
                stage=PipelineStage.CITATION_VALIDATION,
                latency_ms=round(lat_val, 2),
                status="success" if validation_result.is_valid else "warning",
                metadata={
                    "is_valid": validation_result.is_valid,
                    "valid_count": validation_result.valid_count,
                    "invalid_count": validation_result.invalid_count,
                    "errors": validation_result.validation_errors,
                },
            )
        )

        total_latency = (time.perf_counter() - t_pipeline_start) * 1000.0
        first_tok_ms = getattr(llm_resp, "first_token_ms", None) if not is_refusal else None

        telemetry = PipelineTelemetry(
            total_latency_ms=round(total_latency, 2),
            stage_latencies_ms=stage_latencies,
            retrieval_latency_ms=round(total_retrieval_latency, 2),
            llm_latency_ms=round(lat_llm, 2),
            first_token_ms=first_tok_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            retry_count=retry_count,
            retrieval_attempts=retrieval_attempts,
            retrieved_chunks_count=len(retrieved_chunks),
            model_id=llm_model,
            is_refusal=is_refusal,
            validation_passed=validation_result.is_valid,
        )

        return PipelineResult(
            query=query,
            answer=answer_text,
            is_refusal=is_refusal,
            refusal_reason=refusal_reason,
            retrieved_chunks=retrieved_chunks,
            validation=validation_result,
            telemetry=telemetry,
            traces=traces,
        )
