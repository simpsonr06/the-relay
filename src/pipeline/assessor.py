"""Stage 3: Multi-signal evidence sufficiency assessment and answerability checks."""

from __future__ import annotations

from typing import List
from src.pipeline.models import SufficiencyAssessment
from src.retrieval.tool import RetrievalToolResult


class EvidenceAssessor:
    """Evaluates whether retrieved passages provide adequate support to answer the query."""

    def __init__(
        self,
        min_top_score: float = 12.0,
        min_lexical_overlap: float = 0.50,
    ) -> None:
        self.min_top_score = min_top_score
        self.min_lexical_overlap = min_lexical_overlap

    def assess(
        self,
        query_keywords: List[str],
        retrieval_result: RetrievalToolResult,
        attempt: int = 1,
        max_attempts: int = 2,
        refined_query: str | None = None,
    ) -> SufficiencyAssessment:
        """Evaluate evidence sufficiency using multi-signal heuristics.

        Signals:
            1. Total chunks retrieved.
            2. Top BM25 score.
            3. Lexical keyword overlap across top passages.
        """
        if retrieval_result.total_found == 0:
            can_refine = (attempt < max_attempts) and (refined_query is not None)
            return SufficiencyAssessment(
                is_sufficient=False,
                top_score=0.0,
                lexical_overlap_ratio=0.0,
                matched_keywords=[],
                missing_keywords=query_keywords,
                confidence_score=0.0,
                refinement_suggested=can_refine,
                suggested_query=refined_query if can_refine else None,
                rationale="Zero relevant passages found in the research paper index.",
            )

        top_score = retrieval_result.top_score

        # Combine text of top 3 chunks for lexical coverage check
        top_chunks_text = " ".join(
            r.chunk.text.lower() for r in retrieval_result.results[:3]
        )

        matched_keywords = []
        missing_keywords = []
        for kw in query_keywords:
            if kw.lower() in top_chunks_text:
                matched_keywords.append(kw)
            else:
                missing_keywords.append(kw)

        total_kw = len(query_keywords)
        overlap_ratio = len(matched_keywords) / total_kw if total_kw > 0 else 1.0

        # Confidence composite: weighted blend of normalized score and lexical overlap
        score_norm = min(1.0, top_score / 35.0)
        confidence = (score_norm * 0.5) + (overlap_ratio * 0.5)

        is_sufficient = (top_score >= self.min_top_score) and (overlap_ratio >= self.min_lexical_overlap)

        can_refine = (not is_sufficient) and (attempt < max_attempts) and (refined_query is not None)

        if is_sufficient:
            rationale = (
                f"Sufficient evidence detected (BM25 top score: {top_score:.2f}, "
                f"Keyword overlap: {overlap_ratio:.1%}, Matched: {matched_keywords})."
            )
        else:
            rationale = (
                f"Insufficient evidence (BM25 top score: {top_score:.2f} < {self.min_top_score:.1f} "
                f"or Overlap: {overlap_ratio:.1%} < {self.min_lexical_overlap:.1%}). "
                f"Missing key query terms: {missing_keywords}."
            )

        return SufficiencyAssessment(
            is_sufficient=is_sufficient,
            top_score=top_score,
            lexical_overlap_ratio=round(overlap_ratio, 3),
            matched_keywords=matched_keywords,
            missing_keywords=missing_keywords,
            confidence_score=round(confidence, 3),
            refinement_suggested=can_refine,
            suggested_query=refined_query if can_refine else None,
            rationale=rationale,
        )

