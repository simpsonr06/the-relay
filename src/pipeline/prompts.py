"""Prompt engineering templates for grounded scientific question answering and refusals."""

from __future__ import annotations

from typing import List
from src.retrieval.models import Chunk

RAG_SYSTEM_PROMPT = """You are an expert ML research scientist and AI technical assistant for The Relay.
Your task is to answer technical questions strictly and exclusively using the provided research paper excerpts.

STRICT OPERATIONAL RULES:
1. ONLY USE RETRIEVED EVIDENCE: You must base your answer entirely on the facts, equations, and experimental findings presented in the provided context passages. Do NOT extrapolate, hallucinate, or rely on pre-trained assumptions beyond what is stated.
2. CITATION MANDATE: Every substantive technical fact, metric, architecture detail, or claim MUST be cited with its exact source paper title or arXiv ID and page number in brackets.
   Examples of valid citations:
   - [Attention Is All You Need, Page 6]
   - [arXiv: 1706.03762v7, Page 8]
   - [Moshi: A Speech-Text Foundation Model for Real-Time Dialogue, Page 1]
   - [Dynamic Chunking for End-to-End Hierarchical Sequence Modeling, Pages 1-2]
3. DISTINGUISH DIRECT EVIDENCE FROM INFERENCE: If a conclusion is a direct quotation or stated fact, cite it directly. If you synthesize an inference, explicitly state: "Based on the findings in [Paper, Page X], it follows that..."
4. ADMIT UNCERTAINTY: If the retrieved excerpts do not provide complete information on a sub-question, explicitly state what is known from the text and acknowledge the missing details.
5. PRESERVE TECHNICAL TERMINOLOGY: Maintain exact mathematical notation, complexity classes, model names, and domain terminology (e.g. O(n^2 * d), Mimi, H-Net, Inner Monologue).
"""

RAG_USER_PROMPT_TEMPLATE = """Research Paper Context Passages:
{evidence_block}

User Question:
{question}

Provide a comprehensive, technically rigorous answer adhering to the citation mandate:"""


def format_refusal_response(query: str, missing_keywords: List[str]) -> str:
    """Construct an explicit, professional refusal when research evidence is insufficient."""
    missing_str = ", ".join(f"'{k}'" for k in missing_keywords) if missing_keywords else "domain-specific concepts"
    return (
        f"I cannot answer this question based on the provided research library. "
        f"The current index contains only three foundational papers: "
        f"'Attention Is All You Need' (arXiv: 1706.03762v7), "
        f"'Moshi: A Speech-Text Foundation Model for Real-Time Dialogue' (arXiv: 2410.00037v1), and "
        f"'Dynamic Chunking for End-to-End Hierarchical Sequence Modeling' (arXiv: 2507.07955v2). "
        f"The question requires external knowledge regarding {missing_str}, which is not supported by the ingested literature."
    )

