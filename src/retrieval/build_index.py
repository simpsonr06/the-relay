"""Generic CLI for building a BM25 retrieval index from a directory of PDFs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Union

from src.retrieval.chunker import PageAwareChunker
from src.retrieval.extractor import PDFExtractor
from src.retrieval.indexer import BM25Index
from src.retrieval.models import Chunk, RetrievalConfig
from src.retrieval.tool import DEFAULT_INDEX_PATH


def build_index_from_directory(
    input_dir: Union[str, Path],
    output_path: Union[str, Path] = DEFAULT_INDEX_PATH,
    chunk_size: int = 512,
    overlap: int = 64,
    config_name: str = "B",
    recursive: bool = False,
) -> Path:
    """Extract PDFs from a directory, chunk them, build a BM25 index, and save it.

    Args:
        input_dir: Directory containing PDF files to index.
        output_path: Destination JSON file path (or directory) for the built index.
        chunk_size: Maximum token count per chunk.
        overlap: Token overlap between consecutive chunks.
        config_name: Configuration label stored in the index manifest.
        recursive: If True, discover PDF files recursively in subdirectories.

    Returns:
        Path to the saved index JSON file.

    Raises:
        FileNotFoundError: If input_dir does not exist or is not a directory.
        ValueError: If no PDFs are found, a PDF is invalid, or no text chunks are produced.
    """
    in_path = Path(input_dir).resolve()
    if not in_path.exists() or not in_path.is_dir():
        raise FileNotFoundError(f"Input directory not found: {in_path}")

    candidates = sorted(in_path.rglob("*")) if recursive else sorted(in_path.iterdir())
    pdf_files = [
        p for p in candidates if p.is_file() and p.suffix.lower() == ".pdf"
    ]
    if not pdf_files:
        raise ValueError(f"No PDF files found in input directory: {in_path}")

    config = RetrievalConfig(
        name=config_name,
        chunk_size_tokens=chunk_size,
        overlap_tokens=overlap,
    )
    extractor = PDFExtractor()
    chunker = PageAwareChunker()

    all_chunks: List[Chunk] = []
    for pdf_path in pdf_files:
        doc = extractor.extract_document(pdf_path=pdf_path, paper_id=pdf_path.stem)
        chunks = chunker.chunk_document(doc, config)
        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError(f"No extractable text chunks found in PDFs under: {in_path}")

    index = BM25Index(config=config)
    index.build(all_chunks)

    out_path = Path(output_path)
    if out_path.suffix.lower() == ".json":
        target_file = out_path.resolve()
        target_file.parent.mkdir(parents=True, exist_ok=True)
        saved_file = index.save(target_file.parent)
        if saved_file.resolve() != target_file:
            saved_file.replace(target_file)
        return target_file

    return index.save(out_path)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for building a BM25 index."""
    parser = argparse.ArgumentParser(
        prog="python -m src.retrieval.build_index",
        description="Build a BM25 retrieval index from a directory of PDF files.",
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing PDF files to index.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_INDEX_PATH),
        help="Output JSON file path for the BM25 index (default: data/processed/index_B.json).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Maximum tokens per chunk (default: 512).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=64,
        help="Token overlap between consecutive chunks (default: 64).",
    )
    parser.add_argument(
        "--config-name",
        default="B",
        help="Configuration name stored in the index manifest (default: B).",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search subdirectories for PDF files.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for building a BM25 index."""
    args = parse_args(argv)
    try:
        saved_path = build_index_from_directory(
            input_dir=args.input_dir,
            output_path=args.output,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            config_name=args.config_name,
            recursive=args.recursive,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    loaded = BM25Index.load(saved_path)
    print(f"Indexed {len(loaded.chunks)} chunks into {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

