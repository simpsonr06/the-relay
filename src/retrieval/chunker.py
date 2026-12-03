"""Page-aware token-based text chunking with deterministic overlap."""

from __future__ import annotations

from typing import List, NamedTuple, Tuple

from src.retrieval.models import Chunk, ExtractedDocument, RetrievalConfig
from src.retrieval.tokenizer import SimpleTokenizer

# Named tuple tracking token position and page origin
class PageToken(NamedTuple):
    text: str
    start: int
    end: int
    page_number: int


class PageAwareChunker:
    """Partitions page-aware document text into token-bounded chunks."""

    def __init__(self, tokenizer: SimpleTokenizer | None = None) -> None:
        self.tokenizer = tokenizer or SimpleTokenizer()

    def _extract_page_tokens(self, doc: ExtractedDocument) -> List[PageToken]:
        """Flatten document into a sequential stream of tokens with page provenance."""
        stream: List[PageToken] = []
        for page in doc.pages:
            spans = self.tokenizer.tokenize_with_spans(page.cleaned_text)
            for token_str, start, end in spans:
                stream.append(
                    PageToken(
                        text=token_str,
                        start=start,
                        end=end,
                        page_number=page.page_number,
                    )
                )
        return stream

    def _reconstruct_text(
        self,
        doc: ExtractedDocument,
        chunk_tokens: List[PageToken],
    ) -> str:
        """Reconstruct the original text slice corresponding to the token window."""
        if not chunk_tokens:
            return ""

        # Group tokens by page to reconstruct each page's exact character slice
        page_token_map: dict[int, List[PageToken]] = {}
        for tok in chunk_tokens:
            page_token_map.setdefault(tok.page_number, []).append(tok)

        page_lookup = {p.page_number: p.cleaned_text for p in doc.pages}
        page_slices: List[str] = []

        for page_num in sorted(page_token_map.keys()):
            p_tokens = page_token_map[page_num]
            p_text = page_lookup.get(page_num, "")
            first_tok = p_tokens[0]
            last_tok = p_tokens[-1]
            slice_text = p_text[first_tok.start : last_tok.end].strip()
            if slice_text:
                page_slices.append(slice_text)

        return "\n\n".join(page_slices)

    def chunk_document(
        self,
        doc: ExtractedDocument,
        config: RetrievalConfig,
    ) -> List[Chunk]:
        """Partition an ExtractedDocument into chunks according to RetrievalConfig.

        Args:
            doc: ExtractedDocument containing pages of text.
            config: RetrievalConfig specifying chunk_size_tokens and overlap_tokens.

        Returns:
            List of discrete, metadata-rich Chunk instances.
        """
        token_stream = self._extract_page_tokens(doc)
        total_tokens = len(token_stream)

        if total_tokens == 0:
            return []

        chunk_size = config.chunk_size_tokens
        overlap = config.overlap_tokens

        if overlap >= chunk_size:
            raise ValueError(
                f"Overlap tokens ({overlap}) must be strictly less than chunk size ({chunk_size})"
            )

        stride = chunk_size - overlap
        chunks: List[Chunk] = []
        chunk_idx = 1
        pos = 0

        while pos < total_tokens:
            end_pos = min(pos + chunk_size, total_tokens)
            window_tokens = token_stream[pos:end_pos]

            if not window_tokens:
                break

            pages_covered = sorted(set(t.page_number for t in window_tokens))
            chunk_text = self._reconstruct_text(doc, window_tokens)

            chunk_id = f"{doc.paper_id}_{config.name}_{chunk_idx:04d}"

            chunk = Chunk(
                chunk_id=chunk_id,
                paper_id=doc.paper_id,
                paper_title=doc.title,
                text=chunk_text,
                start_page=min(pages_covered),
                end_page=max(pages_covered),
                page_numbers=pages_covered,
                token_count=len(window_tokens),
                char_count=len(chunk_text),
                chunk_index=chunk_idx,
                config_name=config.name,
                metadata={
                    "start_token_idx": pos,
                    "end_token_idx": end_pos,
                },
            )
            chunks.append(chunk)
            chunk_idx += 1

            if end_pos >= total_tokens:
                break

            pos += stride

        return chunks

