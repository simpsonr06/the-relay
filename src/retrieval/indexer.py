"""BM25 inverted index for deterministic top-k chunk retrieval."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from rank_bm25 import BM25Okapi

from src.retrieval.models import Chunk, RetrievalConfig, SearchResult
from src.retrieval.tokenizer import SimpleTokenizer


class BM25Index:
    """Inverted index implementing BM25Okapi ranking over tokenized chunks."""

    def __init__(
        self,
        config: RetrievalConfig,
        tokenizer: Optional[SimpleTokenizer] = None,
    ) -> None:
        self.config = config
        self.tokenizer = tokenizer or SimpleTokenizer()
        self.chunks: List[Chunk] = []
        self._bm25: Optional[BM25Okapi] = None
        self._tokenized_corpus: List[List[str]] = []
        self.build_time_seconds: float = 0.0

    def build(self, chunks: List[Chunk]) -> BM25Index:
        """Construct the BM25 inverted index from a collection of chunks.

        Args:
            chunks: List of Chunk objects to index.

        Returns:
            self for chaining.
        """
        t0 = time.perf_counter()
        self.chunks = list(chunks)
        self._tokenized_corpus = [
            self.tokenizer.bm25_tokenize(chunk.text) for chunk in self.chunks
        ]

        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(
                self._tokenized_corpus,
                k1=self.config.k1,
                b=self.config.b,
            )
            # BM25Okapi's Robertson-Sparck Jones IDF is <= 0 when N < 3 for any term
            # appearing in >= 1 document, which causes valid matches to be filtered out
            # by score > 0.0. Use Lucene's non-negative IDF for small corpora (N < 3)
            # while keeping standard BM25Okapi unchanged for N >= 3.
            corpus_size = len(self._tokenized_corpus)
            if corpus_size < 3:
                doc_freqs: Dict[str, int] = {}
                for tokens in self._tokenized_corpus:
                    for term in set(tokens):
                        doc_freqs[term] = doc_freqs.get(term, 0) + 1
                for term, freq in doc_freqs.items():
                    self._bm25.idf[term] = math.log(
                        1.0 + (corpus_size - freq + 0.5) / (freq + 0.5)
                    )
        else:
            self._bm25 = None

        self.build_time_seconds = time.perf_counter() - t0
        return self

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> List[SearchResult]:
        """Retrieve the top-k highest scoring chunks for a query string.

        Args:
            query: User or evaluation search query.
            top_k: Maximum number of results to return.
            min_score: Optional threshold below which results are excluded.

        Returns:
            List of SearchResult objects ordered by descending score.
        """
        if not self._bm25 or not self.chunks:
            return []

        query_tokens = self.tokenizer.bm25_tokenize(query)
        if not query_tokens:
            return []

        raw_scores = self._bm25.get_scores(query_tokens)

        # Pair scores with chunks and chunk_id for deterministic tie-breaking
        scored_pairs: List[Tuple[float, str, Chunk]] = [
            (float(score), chunk.chunk_id, chunk)
            for score, chunk in zip(raw_scores, self.chunks)
            if score > min_score
        ]

        # Sort descending by score, ascending by chunk_id for deterministic ordering
        scored_pairs.sort(key=lambda item: (-item[0], item[1]))

        results: List[SearchResult] = []
        for rank, (score, _, chunk) in enumerate(scored_pairs[:top_k], start=1):
            results.append(
                SearchResult(
                    chunk=chunk,
                    score=round(score, 6),
                    rank=rank,
                )
            )

        return results

    def save(self, output_dir: Union[str, Path]) -> Path:
        """Persist index configuration and chunk metadata to disk."""
        target_dir = Path(output_dir).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)

        manifest_file = target_dir / f"index_{self.config.name}.json"
        data = {
            "config": self.config.model_dump(),
            "build_time_seconds": self.build_time_seconds,
            "total_chunks": len(self.chunks),
            "chunks": [c.model_dump() for c in self.chunks],
        }

        with open(manifest_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        return manifest_file

    @classmethod
    def load(cls, manifest_file: Union[str, Path]) -> BM25Index:
        """Load chunks and rebuild BM25 index from a persisted manifest."""
        path = Path(manifest_file).resolve()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        config = RetrievalConfig(**data["config"])
        chunks = [Chunk(**c) for c in data["chunks"]]

        index = cls(config=config)
        index.build(chunks)
        index.build_time_seconds = data.get("build_time_seconds", 0.0)
        return index
