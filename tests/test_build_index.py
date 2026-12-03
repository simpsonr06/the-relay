"""Tests for the generic PDF indexing CLI and missing-index guidance."""

import pymupdf
import pytest

from src.retrieval.build_index import build_index_from_directory, main
from src.retrieval.indexer import BM25Index
from src.retrieval.tool import RetrievalTool


def _create_synthetic_pdf(pdf_path, title_text: str, body_text: str) -> None:
    """Create a small valid PDF file at pdf_path for testing."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), f"{title_text}\n{body_text}")
    doc.save(pdf_path)
    doc.close()


def test_build_index_cli_success_and_retrieval(tmp_path, capsys):
    """Verify CLI builds an index from synthetic PDFs, creates parent dirs, and supports retrieval."""
    pdf_dir = tmp_path / "my_papers"
    pdf_dir.mkdir()
    _create_synthetic_pdf(
        pdf_dir / "voice_latency.pdf",
        "Voice Latency Analysis",
        "Real-time voice dialogue requires sub-300ms time to first token and streaming codecs.",
    )
    _create_synthetic_pdf(
        pdf_dir / "chunking_notes.pdf",
        "Dynamic Chunking Notes",
        "Hierarchical sequence modeling groups byte streams into adaptive latent segments.",
    )
    _create_synthetic_pdf(
        pdf_dir / "attention_notes.pdf",
        "Attention Architecture Notes",
        "Scaled dot-product attention projects queries, keys, and values across parallel heads.",
    )

    output_file = tmp_path / "nested" / "processed" / "index.json"
    exit_code = main(
        [
            "--input-dir",
            str(pdf_dir),
            "--output",
            str(output_file),
            "--chunk-size",
            "128",
            "--overlap",
            "16",
        ]
    )

    assert exit_code == 0
    assert output_file.is_file()

    captured = capsys.readouterr()
    assert "Indexed" in captured.out

    # Reload via BM25Index.load and retrieve via RetrievalTool(index_path=...)
    reloaded = BM25Index.load(output_file)
    assert len(reloaded.chunks) >= 2

    tool = RetrievalTool(index_path=output_file)
    res = tool.retrieve("voice dialogue streaming codecs", top_k=2)
    assert res.total_found >= 1
    assert res.results[0].chunk.paper_id == "voice_latency"
    assert res.results[0].chunk.start_page == 1


def test_build_index_missing_input_directory(tmp_path, capsys):
    """Verify clear error when the input directory does not exist."""
    missing_dir = tmp_path / "does_not_exist"
    output_file = tmp_path / "index.json"

    with pytest.raises(FileNotFoundError, match="Input directory not found"):
        build_index_from_directory(missing_dir, output_file)

    exit_code = main(["--input-dir", str(missing_dir), "--output", str(output_file)])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "Input directory not found" in captured.err


def test_build_index_empty_pdf_directory(tmp_path, capsys):
    """Verify clear error when the input directory contains no PDF files."""
    empty_dir = tmp_path / "empty_papers"
    empty_dir.mkdir()
    (empty_dir / "notes.txt").write_text("not a pdf", encoding="utf-8")
    output_file = tmp_path / "index.json"

    with pytest.raises(ValueError, match="No PDF files found"):
        build_index_from_directory(empty_dir, output_file)

    exit_code = main(["--input-dir", str(empty_dir), "--output", str(output_file)])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "No PDF files found" in captured.err


def test_build_index_invalid_pdf_handling(tmp_path, capsys):
    """Verify clear error when a PDF file is corrupted or unreadable."""
    bad_dir = tmp_path / "bad_papers"
    bad_dir.mkdir()
    (bad_dir / "corrupt.pdf").write_bytes(b"not valid pdf bytes %%%%")
    output_file = tmp_path / "index.json"

    with pytest.raises(ValueError, match="Failed to open PDF"):
        build_index_from_directory(bad_dir, output_file)

    exit_code = main(["--input-dir", str(bad_dir), "--output", str(output_file)])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "Failed to open PDF" in captured.err


def test_retrieval_tool_missing_index_guidance(tmp_path):
    """Verify missing-index error explains how to build an index using the CLI."""
    missing_index = tmp_path / "data" / "processed" / "index_B.json"

    with pytest.raises(FileNotFoundError) as exc_info:
        RetrievalTool(index_path=missing_index)

    msg = str(exc_info.value)
    assert "BM25 index file not found" in msg
    assert "python -m src.retrieval.build_index" in msg
    assert "RetrievalTool(index=...)" in msg


def test_build_index_recursive_flag(tmp_path):
    """Verify top-level discovery is default and --recursive indexes subdirectories."""
    root_dir = tmp_path / "papers_tree"
    sub_dir = root_dir / "nested"
    sub_dir.mkdir(parents=True)

    _create_synthetic_pdf(
        root_dir / "top_level.pdf",
        "Top Level Paper",
        "Top level streaming audio synthesis overview.",
    )
    _create_synthetic_pdf(
        sub_dir / "nested_paper.pdf",
        "Nested Paper",
        "Nested hierarchical dynamic chunking details.",
    )

    # Default (non-recursive): only top_level.pdf is indexed
    out_default = tmp_path / "out_default.json"
    assert main(["--input-dir", str(root_dir), "--output", str(out_default)]) == 0
    idx_default = BM25Index.load(out_default)
    assert {c.paper_id for c in idx_default.chunks} == {"top_level"}

    # With --recursive: both top_level.pdf and nested_paper.pdf are indexed
    out_recursive = tmp_path / "out_recursive.json"
    assert main(["--input-dir", str(root_dir), "--output", str(out_recursive), "--recursive"]) == 0
    idx_recursive = BM25Index.load(out_recursive)
    assert {c.paper_id for c in idx_recursive.chunks} == {"top_level", "nested_paper"}
