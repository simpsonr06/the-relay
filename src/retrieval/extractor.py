"""Page-aware PDF document loading, text extraction, and normalization."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Union

import pymupdf

from src.retrieval.models import ExtractedDocument, PageText


class PDFExtractor:
    """Extracts normalized, page-aware text from scientific research PDFs."""

    @staticmethod
    def normalize_text(text: str) -> str:
        """Clean extracted text while preserving technical symbols, numbers, and layout.

        Args:
            text: Raw extracted string from a PDF page.

        Returns:
            Normalized text with fixed hyphenation and standardized whitespace.
        """
        if not text:
            return ""

        # Normalize unicode quotes and dashes
        cleaned = text.replace("“", '"').replace("”", '"')
        cleaned = cleaned.replace("‘", "'").replace("’", "'")
        cleaned = cleaned.replace("—", " - ").replace("–", " - ")

        # Reconnect words hyphenated across line breaks: e.g. "atten-\ntion" -> "attention"
        cleaned = re.sub(r"(\b[A-Za-z]+)-\n([A-Za-z]+\b)", r"\1\2", cleaned)

        # Replace carriage returns and excessive horizontal whitespace
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
        cleaned = re.sub(r"[ \t]+", " ", cleaned)

        # Collapse 3+ consecutive newlines to 2 (preserve paragraph separation)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

        return cleaned.strip()

    def extract_document(
        self,
        pdf_path: Union[str, Path],
        paper_id: str,
        title: Optional[str] = None,
    ) -> ExtractedDocument:
        """Extract all pages from a research PDF preserving page numbers.

        Args:
            pdf_path: Filesystem path to the target PDF.
            paper_id: Canonical identifier (e.g. '1706.03762v7').
            title: Optional title override. If None, inferred from metadata or filename.

        Returns:
            ExtractedDocument containing an array of PageText items.

        Raises:
            FileNotFoundError: If PDF does not exist.
            ValueError: If PDF cannot be parsed or contains 0 pages.
        """
        path = Path(pdf_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"PDF file not found at: {path}")

        try:
            doc = pymupdf.open(path)
        except Exception as e:
            raise ValueError(f"Failed to open PDF at {path}: {e}") from e

        total_pages = len(doc)
        if total_pages == 0:
            doc.close()
            raise ValueError(f"PDF at {path} contains 0 pages.")

        inferred_title = title or doc.metadata.get("title") or path.stem

        pages = []
        for page_idx in range(total_pages):
            page_num = page_idx + 1  # 1-indexed human convention
            page = doc[page_idx]
            raw_text = page.get_text()
            cleaned_text = self.normalize_text(raw_text)

            pages.append(
                PageText(
                    page_number=page_num,
                    raw_text=raw_text,
                    cleaned_text=cleaned_text,
                    char_count=len(cleaned_text),
                    word_count=len(cleaned_text.split()),
                )
            )

        doc.close()

        # Validate that document is not completely blank
        total_chars = sum(p.char_count for p in pages)
        if total_chars == 0:
            raise ValueError(f"Extracted PDF '{path.name}' yielded zero characters across {total_pages} pages.")

        return ExtractedDocument(
            paper_id=paper_id,
            title=inferred_title,
            source_path=str(path),
            total_pages=total_pages,
            pages=pages,
            metadata={"file_size": path.stat().st_size},
        )

