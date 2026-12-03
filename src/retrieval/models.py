"""Data models for document ingestion, page extraction, chunking, and BM25 retrieval."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class PageText(BaseModel):
    """Represents normalized text extracted from a single PDF page."""

    page_number: int  # 1-indexed human-readable page number
    raw_text: str
    cleaned_text: str
    char_count: int = 0
    word_count: int = 0


class ExtractedDocument(BaseModel):
    """Represents a fully ingested research paper with page-by-page text."""

    paper_id: str  # e.g. "1706.03762v7"
    title: str
    source_path: str
    total_pages: int
    pages: List[PageText]
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """Represents a discrete token-based searchable segment of a document."""

    chunk_id: str  # Deterministic identifier, e.g. "1706.03762v7_A_001"
    paper_id: str
    paper_title: str
    text: str
    start_page: int
    end_page: int
    page_numbers: List[int]
    token_count: int
    char_count: int
    chunk_index: int
    config_name: str  # "A", "B", or "C"
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def page_citation(self) -> str:
        """Format human-readable page citation."""
        if self.start_page == self.end_page:
            return f"Page {self.start_page}"
        return f"Pages {self.start_page}-{self.end_page}"


class SearchResult(BaseModel):
    """Represents a scored chunk returned from retrieval."""

    chunk: Chunk
    score: float
    rank: int = 1

    @property
    def formatted_citation(self) -> str:
        """Format structured citation for LLM context injection."""
        return f"[{self.chunk.paper_id} | {self.chunk.paper_title} | {self.chunk.page_citation}]"


class RetrievalConfig(BaseModel):
    """Specification for chunking and BM25 ranking parameters."""

    name: str  # "A", "B", or "C"
    chunk_size_tokens: int
    overlap_tokens: int
    k1: float = 1.5
    b: float = 0.75
