"""Stage 1: Query analysis, technical entity extraction, and query formulation."""

from __future__ import annotations

import re
from typing import List, Tuple
from pydantic import BaseModel

STOP_WORDS = {
    "what", "why", "how", "when", "where", "which", "who", "whom",
    "is", "are", "was", "were", "be", "been", "being",
    "the", "a", "an", "and", "or", "but", "if", "because",
    "as", "until", "while", "of", "at", "by", "for", "with",
    "about", "against", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up",
    "down", "in", "out", "on", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "all", "any",
    "both", "each", "few", "more", "most", "other", "some",
    "such", "no", "nor", "not", "only", "own", "same", "so",
    "than", "too", "very", "can", "will", "just", "should",
    "now", "do", "does", "did", "have", "has", "had",
    "paper", "papers", "explain", "describe", "discuss", "show",
}


class QueryAnalysis(BaseModel):
    """Structured analytical representation of a user question."""

    raw_query: str
    primary_search_query: str
    refined_search_query: str
    extracted_keywords: List[str]
    question_type: str  # "factual", "comparative", "conceptual", "general"


class QueryAnalyzer:
    """Analyzes questions to formulate targeted retrieval queries."""

    def extract_keywords(self, query: str) -> List[str]:
        """Extract informative technical terms and domain entities."""
        tokens = re.findall(r"\b[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*\b", query)
        keywords = [t for t in tokens if t.lower() not in STOP_WORDS and len(t) > 1]
        return keywords

    def infer_question_type(self, query: str) -> str:
        """Infer question type based on syntactic patterns."""
        q_lower = query.lower()
        if any(w in q_lower for w in ["compare", "contrast", "difference", "differ", "versus", "vs"]):
            return "comparative"
        if any(w in q_lower for w in ["why", "how does", "mechanism", "principle", "concept"]):
            return "conceptual"
        if any(w in q_lower for w in ["what", "how many", "which", "score", "bleu", "value", "latency", "factor", "rate"]):
            return "factual"
        return "general"

    def analyze(self, query: str) -> QueryAnalysis:
        """Produce structured query analysis."""
        keywords = self.extract_keywords(query)
        q_type = self.infer_question_type(query)

        # Primary query: full query preserving complete context and phrasing
        primary_query = query.strip()

        # Refined query: focused keywords augmented with domain terms
        refined_terms = list(keywords)
        q_lower = query.lower()
        if "transformer" in q_lower and "attention" not in [k.lower() for k in refined_terms]:
            refined_terms.append("attention")
        if "moshi" in q_lower and "dialogue" not in [k.lower() for k in refined_terms]:
            refined_terms.append("dialogue")
        if "chunking" in q_lower and "hierarchical" not in [k.lower() for k in refined_terms]:
            refined_terms.append("hierarchical")

        refined_query = " ".join(refined_terms) if refined_terms else query.strip()

        return QueryAnalysis(
            raw_query=query,
            primary_search_query=primary_query,
            refined_search_query=refined_query,
            extracted_keywords=keywords,
            question_type=q_type,
        )
