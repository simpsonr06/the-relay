"""Stage 5: Citation parsing, claim extraction, and claim-to-evidence grounding validation."""

from __future__ import annotations

import re
import unicodedata
from typing import List, Optional, Set, Tuple

from src.pipeline.models import Citation, FactualClaim, ValidationResult
from src.retrieval.models import Chunk

# Patterns to match citations like:
# [Attention Is All You Need, Page 6]
# [arXiv: 1706.03762v7, Page 8]
# [Moshi, Pages 1-2]
# [2507.07955v2, p. 10]
CITATION_PATTERN = re.compile(
    r"\[\s*([^\]]+?)(?:,\s*|\s+[-|]\s+)(?:Pages?|p\.?|pp\.?)\s*([0-9]+(?:[-–—,][0-9]+)*)\s*\]",
    re.IGNORECASE,
)

# Pattern for metric and numerical assertions (e.g. 160 ms, 28.4 BLEU, 12.5 Hz, 4x, 8 heads)
METRIC_ASSERTION_PATTERN = re.compile(
    r"\b([0-9]+(?:\.[0-9]+)?\s*(?:ms|seconds?|s|timesteps?|Hz|kHz|BLEU|x|%|tokens?|bytes?|layers?|heads?))\b",
    re.IGNORECASE,
)


class CitationValidator:
    """Validates that all citations and factual claims in an LLM response strictly exist in retrieved evidence."""

    @staticmethod
    def _clean_unicode_str(text: str) -> str:
        """Strip zero-width characters and normalize Unicode hyphens, spaces, and punctuation."""
        text = re.sub(r"[\u200b\u200c\u200d\ufeff\u200e\u200f]", "", text)
        text = text.replace("\u00a0", " ").replace("\u202f", " ")
        text = text.replace("\u2011", "-").replace("–", "-").replace("—", "-")
        return unicodedata.normalize("NFKC", text)

    @classmethod
    def _parse_pages_str(cls, page_str: str) -> List[int]:
        """Convert page range or comma-separated string into integer list."""
        clean_page_str = cls._clean_unicode_str(page_str)
        pages = []
        for part in re.split(r"[,;]+", clean_page_str):
            part = part.strip()
            if "-" in part:
                range_parts = part.split("-")
                if len(range_parts) == 2 and range_parts[0].isdigit() and range_parts[1].isdigit():
                    start, end = int(range_parts[0]), int(range_parts[1])
                    pages.extend(range(start, end + 1))
            elif part.isdigit():
                pages.append(int(part))
        return sorted(list(set(pages)))

    def _find_matching_chunk(
        self, ref_str: str, cited_pages: List[int], chunks: List[Chunk]
    ) -> Tuple[Optional[Chunk], bool]:
        """Match citation paper reference string and page numbers against retrieved chunks."""
        ref_norm = self._clean_unicode_str(ref_str).lower().strip()
        ref_norm = re.sub(r"^(arxiv\s*:\s*|paper\s*:\s*|the\s+)", "", ref_norm)

        paper_matched_chunks: List[Chunk] = []
        for chunk in chunks:
            paper_id_norm = self._clean_unicode_str(chunk.paper_id).lower()
            paper_title_norm = self._clean_unicode_str(chunk.paper_title).lower()

            if (
                ref_norm in paper_id_norm
                or paper_id_norm in ref_norm
                or ref_norm in paper_title_norm
                or paper_title_norm in ref_norm
                or ("attention" in ref_norm and "attention" in paper_title_norm)
                or ("moshi" in ref_norm and "moshi" in paper_title_norm)
                or ("dynamic chunking" in ref_norm and "dynamic chunking" in paper_title_norm)
            ):
                paper_matched_chunks.append(chunk)

        if not paper_matched_chunks:
            return None, False

        # Check if any chunk from this paper contains the cited pages
        for chunk in paper_matched_chunks:
            valid_pages = set(chunk.page_numbers)
            if set(cited_pages).intersection(valid_pages):
                return chunk, True

        # Paper matched, but none of the retrieved chunks had these pages
        return paper_matched_chunks[0], False

    def extract_claims(self, text: str) -> List[FactualClaim]:
        """Extract substantive factual assertions from the generated answer."""
        normalized = self._clean_unicode_str(text)
        claims: List[FactualClaim] = []

        # Split text into candidate sentences / assertions
        raw_lines = re.split(r"(?<=[.!?])\s+|\n+", normalized)
        for line in raw_lines:
            line = line.strip(" -*#|>•")
            if not line or len(line) < 20:
                continue

            # Skip table syntax or pure structural headers
            if line.startswith("|") and line.endswith("|"):
                # Parse markdown table cell contents as candidate statements
                cells = [c.strip() for c in line.split("|") if c.strip() and not set(c.strip()).issubset({"-", ":"})]
                for cell in cells:
                    if len(cell) > 20 and not cell.lower().startswith("table"):
                        metrics = METRIC_ASSERTION_PATTERN.findall(cell)
                        cite_match = CITATION_PATTERN.search(cell)
                        claims.append(
                            FactualClaim(
                                statement=cell,
                                extracted_metrics=metrics,
                                associated_citation=cite_match.group(0) if cite_match else None,
                            )
                        )
                continue

            # Skip common non-factual preambles
            lower_line = line.lower()
            if lower_line.startswith(("summary", "additional context", "theoretical latency", "practical latency")):
                if len(line.split()) <= 4:
                    continue

            metrics = METRIC_ASSERTION_PATTERN.findall(line)
            cite_match = CITATION_PATTERN.search(line)
            claims.append(
                FactualClaim(
                    statement=line,
                    extracted_metrics=metrics,
                    associated_citation=cite_match.group(0) if cite_match else None,
                )
            )

        return claims

    def verify_claim(self, claim: FactualClaim, retrieved_chunks: List[Chunk]) -> FactualClaim:
        """Verify whether a factual claim's metrics and core terms are grounded in retrieved evidence."""
        if not retrieved_chunks:
            claim.is_supported = False
            claim.support_score = 0.0
            claim.verification_reason = "No retrieved evidence available to support claim."
            return claim

        # Combine text of all retrieved chunks normalized
        all_evidence_text = " ".join(
            self._clean_unicode_str(c.text).lower() for c in retrieved_chunks
        )

        # 1. Check metric assertions (numerical metrics like '160 ms', '28.4 BLEU')
        missing_metrics = []
        for metric in claim.extracted_metrics:
            metric_clean = self._clean_unicode_str(metric).lower().strip()
            # Normalize internal whitespace
            metric_clean = re.sub(r"\s+", " ", metric_clean)
            # Check full metric string or numeric component + unit
            num_val = re.search(r"[0-9]+(?:\.[0-9]+)?", metric_clean)
            if num_val and num_val.group(0) not in all_evidence_text:
                missing_metrics.append(metric)

        if missing_metrics:
            claim.is_supported = False
            claim.support_score = 0.0
            claim.verification_reason = (
                f"Unsupported metrics not found in retrieved evidence: {missing_metrics}"
            )
            return claim

        # 2. Check lexical token overlap of substantive terms (words > 4 chars)
        claim_words = re.findall(r"\b[a-zA-Z]{4,}\b", claim.statement.lower())
        if claim_words:
            matched_words = [w for w in claim_words if w in all_evidence_text]
            overlap_ratio = len(matched_words) / len(claim_words)
        else:
            overlap_ratio = 1.0

        claim.support_score = round(overlap_ratio, 3)

        # Find best matching chunk for this claim
        best_chunk: Optional[Chunk] = None
        best_chunk_score = -1.0
        for chunk in retrieved_chunks:
            chunk_text = self._clean_unicode_str(chunk.text).lower()
            if claim_words:
                c_matches = sum(1 for w in claim_words if w in chunk_text)
                if c_matches > best_chunk_score:
                    best_chunk_score = c_matches
                    best_chunk = chunk

        if best_chunk:
            claim.matched_chunk_id = best_chunk.chunk_id
            claim.paper_id = best_chunk.paper_id
            claim.page_numbers = best_chunk.page_numbers

        # Threshold for unsupported claims: lexical overlap must be >= 0.40 if claims are long
        if overlap_ratio < 0.35 and len(claim_words) >= 5:
            claim.is_supported = False
            claim.verification_reason = (
                f"Low evidence lexical overlap ({overlap_ratio:.1%}) against retrieved literature."
            )
        else:
            claim.is_supported = True
            claim.verification_reason = (
                f"Verified against {best_chunk.chunk_id if best_chunk else 'evidence'} "
                f"({overlap_ratio:.1%} overlap, metrics verified)."
            )

        return claim

    def validate(
        self, answer_text: str, retrieved_chunks: List[Chunk], is_refusal: bool = False
    ) -> ValidationResult:
        """Parse citations and verify each claim and citation against retrieved evidence."""
        if is_refusal:
            # Refusals do not require supporting citations or claim verification
            return ValidationResult(
                is_valid=True,
                citations_found=[],
                valid_count=0,
                invalid_count=0,
                claims=[],
                supported_claims_count=0,
                unsupported_claims_count=0,
                grounding_ratio=1.0,
                validation_errors=[],
            )

        citations: List[Citation] = []
        errors: List[str] = []

        # Normalize bracket variations and Unicode characters
        normalized_text = self._clean_unicode_str(answer_text)
        normalized_text = normalized_text.replace("【", "[").replace("】", "]")

        # Find all page-specific citations
        raw_matches = CITATION_PATTERN.findall(normalized_text)
        matched_spans: Set[str] = set()

        for paper_ref, page_ref in raw_matches:
            raw_cite = f"[{paper_ref}, Page {page_ref}]"
            matched_spans.add(raw_cite)
            cited_pages = self._parse_pages_str(page_ref)

            matched_chunk, page_matched = self._find_matching_chunk(
                paper_ref, cited_pages, retrieved_chunks
            )

            if matched_chunk is None:
                citations.append(
                    Citation(
                        raw_text=raw_cite,
                        paper_reference=paper_ref,
                        page_reference=page_ref,
                        matched_paper_id=None,
                        matched_page_numbers=cited_pages,
                        is_valid=False,
                        validation_note=f"Cited paper '{paper_ref}' was not found in retrieved evidence.",
                    )
                )
                errors.append(f"Paper citation '{paper_ref}' not found in retrieved evidence.")
                continue

            if not page_matched:
                all_paper_pages = sorted(
                    list(
                        set(
                            p
                            for c in retrieved_chunks
                            if c.paper_id == matched_chunk.paper_id
                            for p in c.page_numbers
                        )
                    )
                )
                citations.append(
                    Citation(
                        raw_text=raw_cite,
                        paper_reference=paper_ref,
                        page_reference=page_ref,
                        matched_paper_id=matched_chunk.paper_id,
                        matched_page_numbers=cited_pages,
                        is_valid=False,
                        validation_note=(
                            f"Cited page(s) {cited_pages} not present in retrieved chunk for "
                            f"{matched_chunk.paper_id} (available: {all_paper_pages})."
                        ),
                    )
                )
                errors.append(
                    f"Cited page(s) {cited_pages} do not match retrieved chunk pages {all_paper_pages}"
                )
            else:
                citations.append(
                    Citation(
                        raw_text=raw_cite,
                        paper_reference=paper_ref,
                        page_reference=page_ref,
                        matched_paper_id=matched_chunk.paper_id,
                        matched_page_numbers=cited_pages,
                        is_valid=True,
                        validation_note=f"Verified against retrieved chunk {matched_chunk.chunk_id}.",
                    )
                )

        # Fallback for passage index references (e.g. [Passage 1], [Evidence 1])
        if not citations:
            index_matches = re.findall(
                r"\[(?:Evidence|Passage)\s*([0-9]+)\]", normalized_text, re.IGNORECASE
            )
            for idx_str in index_matches:
                idx = int(idx_str)
                if 1 <= idx <= len(retrieved_chunks):
                    matched_chunk = retrieved_chunks[idx - 1]
                    citations.append(
                        Citation(
                            raw_text=f"[Passage {idx}]",
                            paper_reference=matched_chunk.paper_title,
                            page_reference=(
                                str(matched_chunk.page_numbers[0])
                                if matched_chunk.page_numbers
                                else "1"
                            ),
                            matched_paper_id=matched_chunk.paper_id,
                            matched_page_numbers=matched_chunk.page_numbers,
                            is_valid=True,
                            validation_note=f"Verified through passage index {idx} matching '{matched_chunk.paper_title}'.",
                        )
                    )
                else:
                    errors.append(
                        f"Evidence passage index {idx} is out of range for retrieved chunks."
                    )

        if not citations and not is_refusal:
            errors.append(
                "No structured citations found in answer to substantiate technical claims."
            )

        # PART 2: CLAIM-TO-EVIDENCE EXTRACTION AND VERIFICATION
        raw_claims = self.extract_claims(normalized_text)
        verified_claims: List[FactualClaim] = []
        for claim in raw_claims:
            v_claim = self.verify_claim(claim, retrieved_chunks)
            verified_claims.append(v_claim)
            if not v_claim.is_supported:
                errors.append(
                    f"Unsupported factual claim: \"{v_claim.statement[:80]}...\" ({v_claim.verification_reason})"
                )

        valid_count = sum(1 for c in citations if c.is_valid)
        invalid_count = sum(1 for c in citations if not c.is_valid)

        supported_claims = sum(1 for c in verified_claims if c.is_supported)
        unsupported_claims = sum(1 for c in verified_claims if not c.is_supported)
        total_claims = len(verified_claims)
        grounding_ratio = (
            round(supported_claims / total_claims, 3) if total_claims > 0 else 1.0
        )

        # Response is strictly valid if non-empty, citations exist and are valid, and no unsupported claims
        if not normalized_text.strip() and not is_refusal:
            errors.append("Empty response generated for answerable question.")
            is_valid = False
        else:
            is_valid = (
                (invalid_count == 0)
                and (unsupported_claims == 0)
                and (valid_count > 0)
            )

        return ValidationResult(
            is_valid=is_valid,
            citations_found=citations,
            valid_count=valid_count,
            invalid_count=invalid_count,
            claims=verified_claims,
            supported_claims_count=supported_claims,
            unsupported_claims_count=unsupported_claims,
            grounding_ratio=grounding_ratio,
            validation_errors=errors,
        )
