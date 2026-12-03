"""Tests for retrieval engineering: page extraction, chunking, and BM25 indexing."""

import pymupdf
import pytest

from src.retrieval.chunker import PageAwareChunker
from src.retrieval.extractor import PDFExtractor
from src.retrieval.indexer import BM25Index
from src.retrieval.models import Chunk, ExtractedDocument, PageText, RetrievalConfig
from src.retrieval.tokenizer import SimpleTokenizer
from src.retrieval.tool import RetrievalTool


@pytest.fixture
def sample_extracted_doc():
    """Construct a multi-page synthetic ExtractedDocument in memory for chunking tests."""
    pages_content = [
        (
            "Introduction to Attention Mechanisms and Sequence Transduction. "
            "Recurrent neural networks process sequences sequentially, limiting parallelization. "
            "Self-attention connects all positions with constant number of operations. "
            + " ".join(f"attention_token_{i}" for i in range(180))
        ),
        (
            "Multi-Head Attention and Scaled Dot-Product Attention. "
            "Queries, keys, and values are projected into multiple subspaces in parallel. "
            "Scaling by one over square root of key dimension prevents softmax saturation. "
            + " ".join(f"multihead_token_{i}" for i in range(180))
        ),
        (
            "Positional Encoding with Sine and Cosine Functions. "
            "Since the architecture contains no recurrence, positional encodings inject order. "
            "Sine and cosine functions of different frequencies represent relative positions. "
            + " ".join(f"positional_token_{i}" for i in range(180))
        ),
        (
            "Encoder and Decoder Stack Architecture. "
            "Each encoder layer has a self-attention sub-layer and position-wise feed-forward network. "
            "Residual connections and layer normalization stabilize deep gradient flow. "
            + " ".join(f"encoder_token_{i}" for i in range(180))
        ),
        (
            "Training Regime and Translation Quality Benchmarks. "
            "Models are trained with Adam optimizer and warmup learning rate scheduling. "
            "Label smoothing improves perplexity and downstream translation accuracy. "
            + " ".join(f"training_token_{i}" for i in range(180))
        ),
    ]

    pages = [
        PageText(
            page_number=idx,
            raw_text=text,
            cleaned_text=text,
            char_count=len(text),
            word_count=len(text.split()),
        )
        for idx, text in enumerate(pages_content, start=1)
    ]

    return ExtractedDocument(
        paper_id="synthetic_doc_v1",
        title="Synthetic Attention Architecture",
        source_path="memory",
        total_pages=len(pages),
        pages=pages,
    )


@pytest.fixture
def synthetic_chunks():
    """Construct small in-memory Chunk objects across multiple synthetic documents."""
    specs = [
        (
            "doc_alpha_v1_B_0001",
            "doc_alpha_v1",
            "Synthetic Attention Architecture",
            1,
            "Self-attention mechanisms model dependencies across sequence positions without recurrence.",
        ),
        (
            "doc_alpha_v1_B_0002",
            "doc_alpha_v1",
            "Synthetic Attention Architecture",
            2,
            "Multi-Head Attention computes Scaled Dot-Product Attention across parallel projection heads.",
        ),
        (
            "doc_alpha_v1_B_0003",
            "doc_alpha_v1",
            "Synthetic Attention Architecture",
            3,
            "Positional Encoding uses sine and cosine waves of varying wavelengths on page three.",
        ),
        (
            "doc_alpha_v1_B_0004",
            "doc_alpha_v1",
            "Synthetic Attention Architecture",
            4,
            "Encoder and decoder stacks combine residual connections with layer normalization.",
        ),
        (
            "doc_beta_v1_B_0001",
            "doc_beta_v1",
            "Synthetic Dialogue Audio Modeling",
            1,
            "Full-duplex spoken dialogue systems require low-latency streaming audio codecs.",
        ),
        (
            "doc_beta_v1_B_0002",
            "doc_beta_v1",
            "Synthetic Dialogue Audio Modeling",
            2,
            "Inner monologue time-aligned text tokens guide acoustic generation in real time.",
        ),
        (
            "doc_beta_v1_B_0003",
            "doc_beta_v1",
            "Synthetic Dialogue Audio Modeling",
            5,
            "Acoustic delay patterns balance speech quality and interactive conversational latency.",
        ),
        (
            "doc_gamma_v1_B_0001",
            "doc_gamma_v1",
            "Synthetic Hierarchical Chunking",
            1,
            "Dynamic chunking learns content-aware boundaries for hierarchical sequence modeling.",
        ),
        (
            "doc_gamma_v1_B_0002",
            "doc_gamma_v1",
            "Synthetic Hierarchical Chunking",
            4,
            "Routing modules compress fine-grained byte streams into coarser latent representations.",
        ),
        (
            "doc_gamma_v1_B_0003",
            "doc_gamma_v1",
            "Synthetic Hierarchical Chunking",
            7,
            "Tokenizer-free sequence models improve robustness to spelling noise and rare morphology.",
        ),
    ]

    chunks = []
    for idx, (cid, pid, title, page, text) in enumerate(specs):
        chunks.append(
            Chunk(
                chunk_id=cid,
                paper_id=pid,
                paper_title=title,
                text=text,
                start_page=page,
                end_page=page,
                page_numbers=[page],
                token_count=len(text.split()),
                char_count=len(text),
                chunk_index=idx,
                config_name="B",
            )
        )
    return chunks


def test_pdf_extractor_with_synthetic_pdf(tmp_path):
    """Verify PDFExtractor extracts pages, normalizes hyphenation, and preserves metadata."""
    pdf_path = tmp_path / "synthetic_paper.pdf"
    doc = pymupdf.open()

    page1 = doc.new_page()
    page1.insert_text((72, 72), "Synthetic Paper Title\nAtten-\ntion mechanisms on page one.")
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Second page content with multiple   spaces.")
    doc.save(pdf_path)
    doc.close()

    extractor = PDFExtractor()
    extracted = extractor.extract_document(pdf_path, "syn_001", "Synthetic Paper Title")

    assert extracted.paper_id == "syn_001"
    assert extracted.title == "Synthetic Paper Title"
    assert extracted.total_pages == 2
    assert len(extracted.pages) == 2
    assert extracted.pages[0].page_number == 1
    assert "Attention mechanisms" in extracted.pages[0].cleaned_text
    assert extracted.pages[1].page_number == 2
    assert "multiple spaces." in extracted.pages[1].cleaned_text
    assert extractor.normalize_text('“test” — example') == '"test" - example'


def test_page_metadata_preservation(sample_extracted_doc):
    """Verify that document pages strictly preserve page numbers and text statistics."""
    assert sample_extracted_doc.total_pages == 5
    assert len(sample_extracted_doc.pages) == 5

    for idx, page in enumerate(sample_extracted_doc.pages, start=1):
        assert page.page_number == idx
        assert len(page.cleaned_text) > 0
        assert page.char_count == len(page.cleaned_text)
        assert page.word_count > 0


def test_chunk_size_limits_and_token_counts(sample_extracted_doc):
    """Verify that chunking strictly obeys token limits across configurations A, B, and C."""
    chunker = PageAwareChunker()

    for config in [
        RetrievalConfig(name="A", chunk_size_tokens=256, overlap_tokens=32),
        RetrievalConfig(name="B", chunk_size_tokens=512, overlap_tokens=64),
        RetrievalConfig(name="C", chunk_size_tokens=1024, overlap_tokens=128),
    ]:
        chunks = chunker.chunk_document(sample_extracted_doc, config)
        assert len(chunks) > 0

        for chunk in chunks:
            assert chunk.token_count <= config.chunk_size_tokens
            assert chunk.token_count > 0
            assert chunk.char_count > 0
            assert chunk.paper_id == sample_extracted_doc.paper_id
            assert len(chunk.page_numbers) > 0
            assert chunk.start_page == min(chunk.page_numbers)
            assert chunk.end_page == max(chunk.page_numbers)


def test_overlap_correctness():
    """Verify that sliding window overlap matches exact token counts between consecutive chunks."""
    chunker = PageAwareChunker()
    tokenizer = SimpleTokenizer()

    words = [f"word{i:04d}" for i in range(1000)]
    synthetic_text = " ".join(words)

    synthetic_doc = ExtractedDocument(
        paper_id="synthetic_001",
        title="Synthetic Test Doc",
        source_path="memory",
        total_pages=1,
        pages=[
            PageText(
                page_number=1,
                raw_text=synthetic_text,
                cleaned_text=synthetic_text,
                char_count=len(synthetic_text),
                word_count=len(words),
            )
        ],
    )

    config = RetrievalConfig(name="test", chunk_size_tokens=100, overlap_tokens=20)
    chunks = chunker.chunk_document(synthetic_doc, config)

    assert len(chunks) > 1

    for idx in range(len(chunks) - 1):
        c1 = chunks[idx]
        c2 = chunks[idx + 1]

        t1 = tokenizer.tokenize(c1.text)
        t2 = tokenizer.tokenize(c2.text)

        suffix_c1 = t1[-20:]
        prefix_c2 = t2[:20]
        assert suffix_c1 == prefix_c2, f"Mismatch in overlap between chunk {idx} and {idx+1}"


def test_empty_text_handling():
    """Verify that empty pages or empty documents do not cause failures or spurious chunks."""
    chunker = PageAwareChunker()
    empty_doc = ExtractedDocument(
        paper_id="empty_001",
        title="Empty Doc",
        source_path="memory",
        total_pages=1,
        pages=[
            PageText(
                page_number=1,
                raw_text="   \n\n  ",
                cleaned_text="",
                char_count=0,
                word_count=0,
            )
        ],
    )

    chunks = chunker.chunk_document(empty_doc, RetrievalConfig(name="test", chunk_size_tokens=256, overlap_tokens=32))
    assert chunks == []

    index = BM25Index(config=RetrievalConfig(name="test", chunk_size_tokens=256, overlap_tokens=32))
    index.build([])
    results = index.search("query")
    assert results == []


def test_bm25_index_construction_and_serialization(synthetic_chunks, tmp_path):
    """Verify BM25 index builds, serializes, and deserializes deterministically."""
    config = RetrievalConfig(name="B", chunk_size_tokens=512, overlap_tokens=64)

    index1 = BM25Index(config=config)
    index1.build(synthetic_chunks)

    results1 = index1.search("Multi-Head Attention", top_k=3)
    assert len(results1) >= 1
    assert results1[0].chunk.chunk_id == "doc_alpha_v1_B_0002"

    save_file = index1.save(tmp_path)
    assert save_file.is_file()

    index2 = BM25Index.load(save_file)
    results2 = index2.search("Multi-Head Attention", top_k=3)

    assert len(results1) == len(results2)
    for r1, r2 in zip(results1, results2):
        assert r1.chunk.chunk_id == r2.chunk.chunk_id
        assert pytest.approx(r1.score, rel=1e-5) == r2.score


def test_ranking_consistency_and_determinism(synthetic_chunks):
    """Verify that repeated searches produce 100% deterministic results."""
    config = RetrievalConfig(name="B", chunk_size_tokens=512, overlap_tokens=64)

    index = BM25Index(config=config)
    index.build(synthetic_chunks)

    query = "scaled dot product attention projection heads"
    res_first = index.search(query, top_k=5)
    assert len(res_first) > 0

    for _ in range(5):
        res = index.search(query, top_k=5)
        assert [r.chunk.chunk_id for r in res] == [r.chunk.chunk_id for r in res_first]
        assert [r.score for r in res] == [r.score for r in res_first]


def test_correct_paper_attribution(synthetic_chunks):
    """Verify that BM25 queries correctly attribute target synthetic documents."""
    config = RetrievalConfig(name="B", chunk_size_tokens=512, overlap_tokens=64)

    index = BM25Index(config=config)
    index.build(synthetic_chunks)

    res_alpha = index.search("Scaled Dot-Product Attention projection heads", top_k=1)
    assert res_alpha[0].chunk.paper_id == "doc_alpha_v1"

    res_beta = index.search("Inner monologue time-aligned text tokens", top_k=1)
    assert res_beta[0].chunk.paper_id == "doc_beta_v1"

    res_gamma = index.search("Dynamic chunking hierarchical sequence modeling", top_k=1)
    assert res_gamma[0].chunk.paper_id == "doc_gamma_v1"


def test_correct_page_attribution(synthetic_chunks):
    """Verify that chunks accurately map to source pages containing the search terms."""
    config = RetrievalConfig(name="B", chunk_size_tokens=512, overlap_tokens=64)

    index = BM25Index(config=config)
    index.build(synthetic_chunks)

    res = index.search("Positional Encoding sine cosine", top_k=3)
    top_chunk = res[0].chunk
    assert 3 in top_chunk.page_numbers
    assert top_chunk.start_page == 3
    assert top_chunk.end_page == 3


def test_unknown_answer_and_gibberish_handling(synthetic_chunks):
    """Verify that out-of-domain / gibberish queries return 0 or distinct low scores."""
    config = RetrievalConfig(name="B", chunk_size_tokens=512, overlap_tokens=64)

    index = BM25Index(config=config)
    index.build(synthetic_chunks)

    res_gibberish = index.search("zzzyyyxxx123456789 nonexistentsymbol", top_k=5)
    assert res_gibberish == []

    res_ood = index.search("quantum annealing topological qubit hamiltonian", top_k=1)
    res_indomain = index.search("self-attention encoder decoder layers", top_k=1)

    score_ood = res_ood[0].score if res_ood else 0.0
    score_indomain = res_indomain[0].score if res_indomain else 0.0
    assert score_indomain > score_ood


def test_retrieval_tool_reranking_toggle(synthetic_chunks):
    """Verify that RetrievalTool re-ranking toggles correctly and returns ranked SearchResult items."""
    config = RetrievalConfig(name="B", chunk_size_tokens=512, overlap_tokens=64)

    index = BM25Index(config=config)
    index.build(synthetic_chunks)

    tool = RetrievalTool(index=index)

    res_no_rerank = tool.retrieve("Scaled Dot-Product Attention", top_k=3, rerank=False)
    assert res_no_rerank.rerank_applied is False
    assert len(res_no_rerank.results) >= 1

    res_rerank = tool.retrieve("Scaled Dot-Product Attention", top_k=3, rerank=True)
    assert res_rerank.rerank_applied is True
    assert len(res_rerank.results) >= 1
    for expected_rank, item in enumerate(res_rerank.results, start=1):
        assert item.rank == expected_rank


def test_small_corpus_bm25_one_two_three_chunks():
    """Verify small corpora (1, 2, 3 chunks) retrieve valid matches, preserve ranking, and return [] on misses."""
    config = RetrievalConfig(name="B", chunk_size_tokens=512, overlap_tokens=64)
    c1 = Chunk(
        chunk_id="c1",
        paper_id="p1",
        paper_title="Paper 1",
        text="Real-time voice dialogue uses streaming codecs and low latency.",
        start_page=1,
        end_page=1,
        page_numbers=[1],
        token_count=9,
        char_count=63,
        chunk_index=1,
        config_name="B",
    )
    c2 = Chunk(
        chunk_id="c2",
        paper_id="p2",
        paper_title="Paper 2",
        text="Hierarchical chunking processes voice bytes into latent segments.",
        start_page=1,
        end_page=1,
        page_numbers=[1],
        token_count=8,
        char_count=65,
        chunk_index=1,
        config_name="B",
    )
    c3 = Chunk(
        chunk_id="c3",
        paper_id="p3",
        paper_title="Paper 3",
        text="Scaled dot-product attention computes parallel query key projections.",
        start_page=1,
        end_page=1,
        page_numbers=[1],
        token_count=8,
        char_count=69,
        chunk_index=1,
        config_name="B",
    )

    # N = 1
    idx1 = BM25Index(config=config).build([c1])
    res1 = idx1.search("voice dialogue streaming codecs", top_k=3)
    assert len(res1) == 1
    assert res1[0].chunk.chunk_id == "c1"
    assert res1[0].score > 0.0
    assert idx1.search("quantum annealing", top_k=3) == []

    # N = 2
    idx2 = BM25Index(config=config).build([c1, c2])
    res2 = idx2.search("voice dialogue streaming codecs", top_k=3)
    assert len(res2) == 2
    assert res2[0].chunk.chunk_id == "c1"
    assert res2[0].score > res2[1].score > 0.0
    assert idx2.search("quantum annealing", top_k=3) == []

    # N = 3
    idx3 = BM25Index(config=config).build([c1, c2, c3])
    res3 = idx3.search("voice dialogue streaming codecs", top_k=3)
    assert len(res3) >= 1
    assert res3[0].chunk.chunk_id == "c1"
    assert res3[0].score > 0.0
    assert idx3.search("quantum annealing", top_k=3) == []
