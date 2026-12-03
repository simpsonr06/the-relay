"""Unit and integration tests for the 5-stage Agentic RAG pipeline."""

import asyncio
from unittest.mock import AsyncMock, MagicMock
import pytest

from src.pipeline.analyzer import QueryAnalyzer
from src.pipeline.assessor import EvidenceAssessor
from src.pipeline.models import PipelineResult, PipelineStage, ValidationResult
from src.pipeline.orchestrator import AgenticRAGPipeline
from src.pipeline.validator import CitationValidator
from src.providers.groq_client import GroqProvider
from src.providers.models import LLMResponse, TokenUsage
from src.retrieval.indexer import BM25Index
from src.retrieval.models import Chunk, RetrievalConfig, SearchResult
from src.retrieval.tool import RetrievalTool, RetrievalToolResult


@pytest.fixture
def sample_chunk():
    """Sample chunk fixture from Attention Is All You Need."""
    return Chunk(
        chunk_id="1706.03762v7_B_0005",
        paper_id="1706.03762v7",
        paper_title="Attention Is All You Need",
        text=(
            "We propose a new simple network architecture, the Transformer, based solely on attention "
            "mechanisms, dispensing with recurrence and convolutions entirely. On the WMT 2014 English-to-German "
            "translation task, our model achieves 28.4 BLEU, establishing a new state of the art."
        ),
        start_page=1,
        end_page=1,
        page_numbers=[1],
        token_count=65,
        char_count=350,
        chunk_index=5,
        config_name="B",
    )


def test_retrieval_tool_invocation(sample_chunk):
    """Verify RetrievalTool executes BM25 search over an in-memory index and returns provenance."""
    distractor_chunks = [
        Chunk(
            chunk_id=f"syn_dist_B_{i:04d}",
            paper_id=f"syn_dist_{i}",
            paper_title=f"Synthetic Distractor {i}",
            text=f"Unrelated topic {i} discussing audio codecs, residual quantization, and byte-level routing.",
            start_page=1,
            end_page=1,
            page_numbers=[1],
            token_count=12,
            char_count=85,
            chunk_index=i,
            config_name="B",
        )
        for i in range(1, 7)
    ]
    index = BM25Index(config=RetrievalConfig(name="B", chunk_size_tokens=512, overlap_tokens=64))
    index.build([sample_chunk, *distractor_chunks])

    tool = RetrievalTool(index=index)
    res = tool.retrieve("Transformer WMT 2014 BLEU attention", top_k=3)

    assert isinstance(res, RetrievalToolResult)
    assert res.total_found > 0
    assert len(res.results) <= 3
    assert res.top_score > 0
    assert res.latency_ms >= 0

    records = res.get_provenance_records()
    assert len(records) > 0
    assert "chunk_id" in records[0]
    assert "paper_id" in records[0]
    assert "page_citation" in records[0]

    block = res.format_evidence_block()
    assert "Paper:" in block
    assert "BM25 Score:" in block


def test_query_analyzer():
    """Verify QueryAnalyzer extracts informative keywords and question classification."""
    analyzer = QueryAnalyzer()
    analysis = analyzer.analyze("What BLEU score did the Transformer achieve on WMT 2014 English-to-German?")

    assert "BLEU" in analysis.extracted_keywords
    assert "Transformer" in analysis.extracted_keywords
    assert "WMT" in analysis.extracted_keywords
    assert analysis.question_type == "factual"
    assert "what" not in [k.lower() for k in analysis.extracted_keywords]


def test_evidence_assessor_sufficient_and_insufficient(sample_chunk):
    """Verify EvidenceAssessor detects sufficient evidence and flags insufficient evidence."""
    assessor = EvidenceAssessor(min_top_score=14.0, min_lexical_overlap=0.3)

    # 1. High score & high overlap -> Sufficient
    retrieval_good = RetrievalToolResult(
        query="Transformer BLEU score",
        top_k=1,
        results=[SearchResult(chunk=sample_chunk, score=28.5, rank=1)],
        latency_ms=1.2,
        total_found=1,
        top_score=28.5,
    )
    res_good = assessor.assess(
        query_keywords=["Transformer", "BLEU"],
        retrieval_result=retrieval_good,
        attempt=1,
    )
    assert res_good.is_sufficient is True
    assert res_good.lexical_overlap_ratio == 1.0

    # 2. Low score or zero chunks -> Insufficient
    retrieval_bad = RetrievalToolResult(
        query="quantum annealing topological qubits",
        top_k=1,
        results=[],
        latency_ms=0.5,
        total_found=0,
        top_score=0.0,
    )
    res_bad = assessor.assess(
        query_keywords=["quantum", "annealing", "qubits"],
        retrieval_result=retrieval_bad,
        attempt=1,
        refined_query="quantum physics",
    )
    assert res_bad.is_sufficient is False
    assert res_bad.refinement_suggested is True
    assert res_bad.suggested_query == "quantum physics"


def test_citation_validator_valid_and_invalid(sample_chunk):
    """Verify CitationValidator validates true citations and catches hallucinations."""
    validator = CitationValidator()
    chunks = [sample_chunk]  # Attention Is All You Need, Page 1

    # Case 1: Valid citation matching retrieved chunk
    valid_text = (
        "The Transformer achieved 28.4 BLEU on the WMT 2014 English-to-German translation task "
        "[Attention Is All You Need, Page 1]."
    )
    res_valid = validator.validate(valid_text, chunks)
    assert res_valid.is_valid is True
    assert res_valid.valid_count == 1
    assert res_valid.invalid_count == 0

    # Case 2: Hallucinated page number (Page 99 doesn't exist in chunk)
    invalid_page_text = (
        "The Transformer achieved 28.4 BLEU [Attention Is All You Need, Page 99]."
    )
    res_invalid_page = validator.validate(invalid_page_text, chunks)
    assert res_invalid_page.is_valid is False
    assert res_invalid_page.invalid_count == 1
    assert any("do not match" in err for err in res_invalid_page.validation_errors)

    # Case 3: Hallucinated paper reference not retrieved
    invalid_paper_text = (
        "The model is evaluated using [ResNet Architecture, Page 4]."
    )
    res_invalid_paper = validator.validate(invalid_paper_text, chunks)
    assert res_invalid_paper.is_valid is False
    assert res_invalid_paper.invalid_count == 1
    assert any("not found in retrieved evidence" in err.lower() for err in res_invalid_paper.validation_errors)


def test_end_to_end_orchestration_grounded_answer(sample_chunk):
    """Verify full 5-stage pipeline for a supported question with mocked LLM."""
    async def _test():
        mock_retrieval_tool = MagicMock()
        mock_retrieval_tool.retrieve.return_value = RetrievalToolResult(
            query="Transformer BLEU score",
            top_k=3,
            results=[SearchResult(chunk=sample_chunk, score=30.0, rank=1)],
            latency_ms=1.5,
            total_found=1,
            top_score=30.0,
        )

        mock_provider = MagicMock()
        mock_provider.default_model = "openai/gpt-oss-20b"
        mock_provider.complete = AsyncMock(
            return_value=LLMResponse(
                content=(
                    "The Transformer achieves 28.4 BLEU on the WMT 2014 English-to-German task "
                    "[Attention Is All You Need, Page 1]."
                ),
                model="openai/gpt-oss-20b",
                usage=TokenUsage(prompt_tokens=200, completion_tokens=30, total_tokens=230),
                latency_ms=350.0,
                finish_reason="stop",
                retry_count=0,
            )
        )

        pipeline = AgenticRAGPipeline(
            retrieval_tool=mock_retrieval_tool,
            provider=mock_provider,
        )

        result = await pipeline.run("What BLEU score did the Transformer achieve on WMT 2014?")
        assert isinstance(result, PipelineResult)
        assert result.is_refusal is False
        assert "[Attention Is All You Need, Page 1]" in result.answer
        assert result.validation.is_valid is True
        assert result.telemetry.prompt_tokens == 200
        assert result.telemetry.completion_tokens == 30
        assert len(result.traces) == 5  # Exactly 5 stages traced
        assert result.traces[0].stage == PipelineStage.QUERY_ANALYSIS
        assert result.traces[1].stage == PipelineStage.RETRIEVAL
        assert result.traces[2].stage == PipelineStage.EVIDENCE_ASSESSMENT
        assert result.traces[3].stage == PipelineStage.ANSWER_GENERATION
        assert result.traces[4].stage == PipelineStage.CITATION_VALIDATION

    asyncio.run(_test())


def test_end_to_end_orchestration_refusal_on_negative_control():
    """Verify that unanswerable queries cleanly trigger the refusal route."""
    async def _test():
        # Zero chunks found
        mock_retrieval_tool = MagicMock()
        mock_retrieval_tool.retrieve.return_value = RetrievalToolResult(
            query="quantum annealing qubit coupling topology",
            top_k=3,
            results=[],
            latency_ms=0.8,
            total_found=0,
            top_score=0.0,
        )

        mock_provider = MagicMock()
        mock_provider.default_model = "openai/gpt-oss-20b"
        mock_provider.complete = AsyncMock()  # Should NOT be called

        pipeline = AgenticRAGPipeline(
            retrieval_tool=mock_retrieval_tool,
            provider=mock_provider,
            max_retrieval_attempts=2,
        )

        result = await pipeline.run("What quantum annealing schedule is recommended for QUBO?")
        assert result.is_refusal is True
        assert "I cannot answer this question based on the provided research library" in result.answer
        assert result.refusal_reason is not None
        # Verify LLM was NOT invoked
        assert mock_provider.complete.call_count == 0
        assert result.telemetry.is_refusal is True
        assert result.validation.is_valid is True

    asyncio.run(_test())
