"""Callable retrieval tool wrapping BM25 index with structured provenance output."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field

from src.retrieval.indexer import BM25Index
from src.retrieval.models import Chunk, SearchResult

DEFAULT_INDEX_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "processed" / "index_B.json"


class RetrievalToolResult(BaseModel):
    """Structured response from the retrieval tool containing scored chunks and metadata."""

    query: str
    top_k: int
    results: List[SearchResult]
    latency_ms: float
    total_found: int
    top_score: float = 0.0
    rerank_applied: bool = False

    def format_evidence_block(self, max_chunks: Optional[int] = None) -> str:
        """Format retrieved passages into a clean context block with exact citations."""
        limit = max_chunks if max_chunks is not None else len(self.results)
        items = self.results[:limit]
        if not items:
            return "(No relevant research paper passages found.)"

        blocks = []
        for i, res in enumerate(items, start=1):
            chunk = res.chunk
            header = (
                f"[Evidence {i}] Paper: \"{chunk.paper_title}\" (arXiv: {chunk.paper_id}) | "
                f"{chunk.page_citation} | Chunk: {chunk.chunk_id} | BM25 Score: {res.score:.2f}"
            )
            blocks.append(f"{header}\n{chunk.text}")

        return "\n\n" + ("\n\n" + "-" * 50 + "\n\n").join(blocks) + "\n\n"

    def get_provenance_records(self) -> List[Dict[str, Any]]:
        """Return raw provenance records for downstream verification."""
        records = []
        for res in self.results:
            c = res.chunk
            records.append({
                "chunk_id": c.chunk_id,
                "paper_id": c.paper_id,
                "paper_title": c.paper_title,
                "start_page": c.start_page,
                "end_page": c.end_page,
                "page_citation": c.page_citation,
                "score": res.score,
                "rank": res.rank,
                "text": c.text,
            })
        return records


class RetrievalTool:
    """Callable tool executing deterministic BM25 search with optional lexical-semantic re-ranking."""

    def __init__(
        self,
        index: Optional[BM25Index] = None,
        index_path: Optional[Union[str, Path]] = None,
        default_top_k: int = 5,
        rerank: bool = False,
    ) -> None:
        self.default_top_k = default_top_k
        self.rerank = rerank

        if index is not None:
            self.index = index
        else:
            target_path = Path(index_path).resolve() if index_path else DEFAULT_INDEX_PATH
            if not target_path.is_file():
                raise FileNotFoundError(
                    f"BM25 index file not found at {target_path}. "
                    "Build an index from your PDF directory first:\n"
                    f"  python -m src.retrieval.build_index --input-dir ./my-papers --output {target_path}\n"
                    "Or pass an in-memory BM25Index directly via RetrievalTool(index=...)."
                )
            self.index = BM25Index.load(target_path)

    def _rerank_candidates(self, query: str, candidates: List[SearchResult], top_k: int) -> List[SearchResult]:
        """Re-rank candidate chunks using query term proximity, n-gram density, and BM25 blending."""
        if not candidates:
            return []

        tokens = [w.lower() for w in re.findall(r"\b[a-zA-Z0-9_\-]+\b", query) if len(w) > 2]
        bigrams = [f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens) - 1)] if len(tokens) > 1 else []

        max_bm25 = max((c.score for c in candidates), default=1.0)
        max_bm25 = max_bm25 if max_bm25 > 0 else 1.0

        scored_candidates = []
        for cand in candidates:
            text_lower = cand.chunk.text.lower()

            # Keyword coverage
            term_hits = sum(1 for t in set(tokens) if t in text_lower)
            term_ratio = term_hits / max(1, len(set(tokens)))

            # Bigram coverage
            bigram_hits = sum(1 for b in set(bigrams) if b in text_lower)
            bigram_ratio = bigram_hits / max(1, len(set(bigrams))) if bigrams else 0.0

            # Normalized BM25 score
            norm_bm25 = cand.score / max_bm25

            # Combined score: 60% BM25, 25% keyword coverage, 15% bigram coverage
            rerank_score = round(0.60 * norm_bm25 + 0.25 * term_ratio + 0.15 * bigram_ratio, 4)

            scored_candidates.append((rerank_score, cand))

        # Sort by rerank_score descending, tie-break on original BM25
        scored_candidates.sort(key=lambda x: (x[0], x[1].score), reverse=True)

        reranked_results: List[SearchResult] = []
        for rank, (score, cand) in enumerate(scored_candidates[:top_k], start=1):
            reranked_results.append(
                SearchResult(
                    chunk=cand.chunk,
                    score=cand.score,
                    rank=rank,
                )
            )

        return reranked_results

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        rerank: Optional[bool] = None,
    ) -> RetrievalToolResult:
        """Execute search and return provenance-preserving results."""
        k = top_k if top_k is not None else self.default_top_k
        apply_rerank = self.rerank if rerank is None else rerank
        t0 = time.perf_counter()

        if apply_rerank:
            candidate_k = min(len(self.index.chunks), max(k * 3, 10))
            raw_candidates = self.index.search(query, top_k=candidate_k)
            results = self._rerank_candidates(query, raw_candidates, top_k=k)
        else:
            results = self.index.search(query, top_k=k)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        top_score = results[0].score if results else 0.0

        return RetrievalToolResult(
            query=query,
            top_k=k,
            results=results,
            latency_ms=round(latency_ms, 3),
            total_found=len(results),
            top_score=top_score,
            rerank_applied=apply_rerank,
        )

    def __call__(self, query: str, top_k: Optional[int] = None, rerank: Optional[bool] = None) -> RetrievalToolResult:
        """Allow direct tool invocation via instance call."""
        return self.retrieve(query=query, top_k=top_k, rerank=rerank)

