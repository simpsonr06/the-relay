"""Tokenization utilities for token-based chunking and BM25 term extraction.

Provides deterministic, reproducible tokenization without external binary dependencies.
"""

from __future__ import annotations

import re
from typing import List, Tuple

# Matches alphanumeric words (including internal hyphens/apostrophes) or standalone punctuation
TOKEN_PATTERN = re.compile(r"\w+(?:[-']\w+)*|[^\w\s]")

# Alphanumeric words for BM25 matching (lowercased, punctuation-free)
BM25_TERM_PATTERN = re.compile(r"\b[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*\b")


class SimpleTokenizer:
    """Deterministic token-level tokenizer supporting span tracking."""

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Split text into discrete token strings."""
        if not text:
            return []
        return TOKEN_PATTERN.findall(text)

    @staticmethod
    def tokenize_with_spans(text: str) -> List[Tuple[str, int, int]]:
        """Split text into (token_str, start_char, end_char) tuples."""
        if not text:
            return []
        return [(match.group(), match.start(), match.end()) for match in TOKEN_PATTERN.finditer(text)]

    @staticmethod
    def count_tokens(text: str) -> int:
        """Count the number of discrete tokens in a string."""
        if not text:
            return 0
        return len(TOKEN_PATTERN.findall(text))

    @staticmethod
    def bm25_tokenize(text: str) -> List[str]:
        """Extract lowercased alphanumeric terms for BM25 inverted index matching."""
        if not text:
            return []
        return [term.lower() for term in BM25_TERM_PATTERN.findall(text)]

