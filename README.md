# The Relay

A Python retrieval-augmented generation (RAG) pipeline, BM25 document indexer, and serving simulation toolkit for grounded question answering over PDF collections.

---

## 1. Project Overview

**The Relay** implements a 5-stage question-answering pipeline that pairs deterministic, page-aware BM25 retrieval with asynchronous LLM inference, evidence gating, and citation validation. It also includes a standalone simulated serving provider and concurrency runner for testing streaming Time-to-First-Token (TTFT), rate-limit handling, and fault injection without making live API calls.

---

## 2. Problem Statement and Objectives

Question answering over technical PDFs requires:
1. **Page-level provenance:** Preserving exact source document identifiers and 1-indexed page numbers through extraction, chunking, retrieval, and citation checks.
2. **Early refusal on weak evidence:** Rejecting unsupported or out-of-domain queries before invoking an LLM, avoiding unnecessary token usage and unsupported generation.
3. **Observable serving behavior:** Tracking stage latencies, TTFT during streaming, retry behavior on transient HTTP errors, and bounded-queue concurrency.

---

## 3. Key Capabilities

- **Page-Aware PDF Ingestion & Chunking (`src/retrieval/`):**
  - `PDFExtractor` extracts per-page text via PyMuPDF (`pymupdf`), normalizes hyphenation/whitespace, and records character and word counts.
  - `PageAwareChunker` partitions documents into token-bounded chunks with configurable overlap while tracking `start_page`, `end_page`, and `page_numbers`.
  - `BM25Index` builds, serializes, and reloads `BM25Okapi` indexes (`rank-bm25`), with a Lucene non-negative IDF fallback for very small corpora (`1` or `2` chunks).
  - `RetrievalTool` wraps `BM25Index` with optional query-term proximity and bigram re-ranking (`rerank=True`).
- **5-Stage Agentic RAG Pipeline (`src/pipeline/`):**
  1. `QueryAnalyzer`: Extracts technical keywords and classifies question intent (`factual`, `comparative`, `conceptual`, `general`).
  2. `RetrievalTool`: Executes BM25 search and formats evidence blocks with document and page provenance.
  3. `EvidenceAssessor`: Checks retrieval count, top BM25 score (`min_top_score=12.0`), and keyword overlap (`min_lexical_overlap=0.50`), triggering bounded query refinement (`max_retrieval_attempts=2`) or local refusal.
  4. `GroqProvider` (or `SimulatedServingProvider`): Generates or streams answers via `run()` / `run_stream()`.
  5. `CitationValidator`: Validates bracketed `[Title/ID, Page X]` citations against retrieved chunks and checks numerical/lexical support.
- **Explicit Retry & Credential Safety (`src/providers/`, `src/relay/`):**
  - `RetryPolicy` classifies retryable errors (`RateLimitError`, `APITimeoutError`, `APIConnectionError`, `InternalServerError`), honors `Retry-After` headers, and fails immediately on `AuthenticationError`.
  - `sanitize_error_message` and `RelayConfig.__repr__` mask API keys (`gsk_***`, `Bearer ***`).
- **Simulated Serving Harness (`src/simulation/`):**
  - `SimulatedServingProvider` models configurable TTFT, inter-token streaming delays, TPM/RPM/daily token budgets, and fault injection (`HTTP_401`, `HTTP_429`, timeouts) for offline testing.
  - `ConcurrencyBenchmarkRunner` executes queued workloads under an `asyncio.Semaphore` and `asyncio.Queue` and computes latency percentiles (`calculate_latency_summary`).

---

## 4. Architecture Overview

```text
User Query
   │
   ▼
[1. QueryAnalyzer] ──► Keywords + Primary / Refined Queries
   │
   ▼
[2. RetrievalTool (BM25Index)] ──► Top-k Chunks + Page Provenance
   │
   ▼
[3. EvidenceAssessor] ──► Insufficient (after max attempts) ──► Local Refusal (0 LLM tokens)
   │
   │ Sufficient
   ▼
[4. LLM Provider (GroqProvider / SimulatedServingProvider)] ──► Answer / StreamChunks
   │
   ▼
[5. CitationValidator] ──► Provenance & Metric Checks ──► PipelineResult
```

### Architecture & Visual Documentation

![The Relay Architecture Overview](docs/architecture-overview.png)

- **Detailed Architecture Specification:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (verified layer descriptions and Mermaid source)
- **Detailed Technical Diagram:** [docs/architecture-detailed.png](docs/architecture-detailed.png) ([SVG](docs/architecture-detailed.svg) · [Mermaid](docs/architecture-detailed.mmd))
- **Executive Summary Carousel (5 Slides):** [docs/linkedin-carousel.pdf](docs/linkedin-carousel.pdf) ([Contact Sheet](docs/linkedin_contact_sheet.png))

---

## 5. Technology Stack

- **Language:** Python 3.14.3 (verified runtime; dependency metadata declares `>=3.11`, though Python 3.11–3.13 have not been directly tested)
- **PDF Extraction:** `pymupdf` (`2.1`)
- **Lexical Retrieval:** `rank-bm25` (`0.2.2`)
- **LLM Client:** `groq` (`1.7.0`)
- **Data Validation:** `pydantic` (`2.14.3`)
- **Configuration:** `python-dotenv` (`1.2.4`)
- **System Telemetry:** `psutil` (`7.2.2`)
- **Testing:** `pytest` (`9.2.0`)

---

## 6. Repository Structure

```text
the-relay-public/
├── .env.example                    # Environment variable template (placeholders only)
├── .gitignore                      # Excludes .env, caches, data/, papers/, PDFs, logs
├── pytest.ini                      # Pytest configuration
├── requirements.txt                # Pinned Python dependencies
├── README.md                       # Project documentation
├── docs/
│   ├── ARCHITECTURE.md             # Verified system architecture and Mermaid specification
│   ├── architecture-overview.png   # Executive 16:9 architecture diagram (PNG & SVG)
│   ├── architecture-detailed.png   # Detailed technical architecture diagram (PNG, SVG & .mmd)
│   ├── linkedin-carousel.pdf       # 5-slide 4:5 presentation overview PDF
│   └── linkedin_contact_sheet.png  # Contact sheet of all 5 presentation slides
├── src/
│   ├── experiments/
│   │   └── retrieval_benchmark.py  # Multi-config retrieval experiment script (requires user corpus/dataset)
│   ├── pipeline/
│   │   ├── analyzer.py             # Stage 1: QueryAnalyzer
│   │   ├── assessor.py             # Stage 3: EvidenceAssessor
│   │   ├── models.py               # Pipeline stages, telemetry, and result models
│   │   ├── orchestrator.py         # AgenticRAGPipeline (run and run_stream)
│   │   ├── prompts.py              # Grounded system and user prompt builders
│   │   └── validator.py            # Stage 5: CitationValidator
│   ├── providers/
│   │   ├── groq_client.py          # GroqProvider async/sync wrapper
│   │   ├── models.py               # LLMResponse, StreamChunk, TokenUsage
│   │   └── retry.py                # RetryPolicy, backoff, Retry-After parsing, sanitization
│   ├── relay/
│   │   └── config.py               # RelayConfig, load_config, get_config, API key validation
│   ├── retrieval/
│   │   ├── build_index.py          # Generic CLI for building a BM25 index from PDFs
│   │   ├── chunker.py              # PageAwareChunker
│   │   ├── extractor.py            # PDFExtractor
│   │   ├── indexer.py              # BM25Index
│   │   ├── models.py               # PageText, ExtractedDocument, Chunk, SearchResult, RetrievalConfig
│   │   ├── tokenizer.py            # SimpleTokenizer
│   │   └── tool.py                 # RetrievalTool and RetrievalToolResult
│   └── simulation/
│       ├── concurrency_runner.py   # ConcurrencyBenchmarkRunner and latency summary
│       ├── fault_injector.py       # Fault injection scenario helpers
│       ├── mock_provider.py        # SimulatedServingProvider (offline serving simulation)
│       ├── models.py               # Simulation result models
│       └── resource_profiler.py    # CPU/memory profiling helper
└── tests/
    ├── test_build_index.py         # CLI indexing, error handling, and missing-index guidance tests
    ├── test_config.py              # Config loading, placeholder rejection, and secret masking tests
    ├── test_pipeline.py            # Pipeline stage and orchestration tests (mocked LLM)
    ├── test_provider.py            # GroqProvider retry, streaming, and sanitization tests (mocked client)
    ├── test_retrieval.py           # PDFExtractor, chunking, BM25, and RetrievalTool tests (synthetic fixtures)
    └── test_serving.py             # SimulatedServingProvider, concurrency, streaming, and fault tests
```

---

## 7. Prerequisites and Verified Python Version

- **Verified Runtime:** Tested on **Python 3.14.3** with the pinned dependencies in `requirements.txt`.
- **Package Metadata Floor (Unverified on 3.11–3.13):** `pymupdf==2.1` declares `Requires-Python: >=3.11` (and other direct dependencies declare `>=3.10` or `>=3.6`), but Python 3.11, 3.12, and 3.13 were **not tested** on this host because Python 3.11 is not installed. Compatibility with Python 3.11 is therefore unverified.
- **Optional Live Inference:** A Groq API key (`GROQ_API_KEY`) is required only if calling `GroqProvider` against the live Groq API. All unit tests and `SimulatedServingProvider` workflows run offline without an API key.

---

## 8. Installation Instructions

Create and activate a virtual environment, then install the pinned dependencies:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 9. Environment Configuration

Copy `.env.example` to `.env` if you plan to run live queries with `GroqProvider`:

```powershell
Copy-Item .env.example .env
```

Environment variables defined in `src/relay/config.py` and `.env.example`:
- `GROQ_API_KEY`: Your Groq API key (placeholder values such as `your_api_key_here` are rejected by `validate_api_key` when `require_api_key=True`).
- `GROQ_MODEL`: Target Groq model ID. Defaults to `llama-3.3-70b-versatile` in both `.env.example` and `src/relay/config.py` (`DEFAULT_GROQ_MODEL`).

---

## 10. PDF Indexing Instructions

Before running `RetrievalTool()` or `AgenticRAGPipeline()` with default disk-backed retrieval, build a BM25 index from a directory containing your PDF files:

### Basic Indexing Command
```bash
python -m src.retrieval.build_index --input-dir ./my-papers --output ./data/processed/index_B.json
```

### Recursive Indexing
To discover `.pdf` files in subdirectories as well as the top-level directory, pass `--recursive`:
```bash
python -m src.retrieval.build_index --input-dir ./my-papers --output ./data/processed/index_B.json --recursive
```

### Supported CLI Arguments and Defaults
| Argument | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `--input-dir` | Yes | — | Directory containing PDF files to index. |
| `--output` | No | `data/processed/index_B.json` | Output JSON file path (or directory). Parent directories are created automatically. |
| `--chunk-size` | No | `512` | Maximum token count per chunk. |
| `--overlap` | No | `64` | Token overlap between consecutive chunks. |
| `--config-name` | No | `B` | Configuration label stored in the index manifest. |
| `--recursive` | No | `False` | Recursively search subdirectories for `.pdf` files. |

---

## 11. Retrieval and Pipeline Usage

### Querying a Built Index
```python
from src.retrieval.tool import RetrievalTool

tool = RetrievalTool(index_path="./data/processed/index_B.json")
result = tool.retrieve("your search query", top_k=5, rerank=False)
print(result.format_evidence_block())
```

### Running the Pipeline with an In-Memory Index and Simulated Provider (Offline)
`SimulatedServingProvider` is an offline simulation harness for testing streaming, rate-limit handling, and fault injection without calling the Groq API:

```python
import asyncio
from src.pipeline.orchestrator import AgenticRAGPipeline
from src.retrieval.tool import RetrievalTool
from src.simulation.mock_provider import SimulatedServingProvider

async def main() -> None:
    tool = RetrievalTool(index_path="./data/processed/index_B.json")
    provider = SimulatedServingProvider(ttft_mean_s=0.05, ttft_jitter_s=0.01)
    pipeline = AgenticRAGPipeline(retrieval_tool=tool, provider=provider)

    result = await pipeline.run("Your question here")
    print(result.answer)
    print("Refusal:", result.is_refusal, "Valid citations:", result.validation.is_valid)

asyncio.run(main())
```

### Running with Live Groq Inference
Ensure `GROQ_API_KEY` is set in `.env` or your environment, then instantiate `AgenticRAGPipeline(retrieval_tool=tool)` (which defaults `provider` to `GroqProvider()`).

---

## 12. Testing Instructions

Run the complete test suite (all tests use synthetic fixtures, temporary directories, and mocked/simulated providers; no API key or external PDFs required):

```bash
python -m pytest -q
```

---

## 13. Current Limitations

- **No prebuilt index included:** A fresh clone contains no `data/processed/index_B.json`. Calling `RetrievalTool()` or `AgenticRAGPipeline()` without building an index first or injecting an in-memory `BM25Index` raises `FileNotFoundError` with build instructions.
- **Lexical retrieval only:** Retrieval uses BM25 (`rank-bm25`) with optional bigram/proximity re-ranking; dense vector embeddings are not implemented.
- **Heuristic evidence and citation validation:** Stage 3 (`EvidenceAssessor`) uses BM25 score and keyword-overlap thresholds, and Stage 5 (`CitationValidator`) checks citation syntax, page-span presence, and numerical/lexical overlap rather than semantic entailment.
- **Simulation vs. live serving:** `SimulatedServingProvider` generates synthetic responses and modeled latencies for controlled testing; it is not a live LLM or production serving backend.
- **Experimental script prerequisites:** `src/experiments/retrieval_benchmark.py` is an offline benchmark harness that expects a local `papers/` directory and `data/processed/evaluation_dataset.json`, which are not distributed in this repository.

---

## 14. Security and Configuration Notes

- Never commit `.env` files or real API keys. `.gitignore` excludes `.env`, `.env.*`, `*.pem`, `*.key`, `data/`, `papers/`, `reports/`, `logs/`, `*.pdf`, and `*.log`, while keeping `.env.example`.
- `RelayConfig` masks `groq_api_key` in `__repr__` and `__str__`, and `sanitize_error_message` redacts `gsk_*` and `Bearer *` tokens from retry/error logs.
- `validate_api_key` rejects empty values and known placeholders (such as `your_api_key_here`) when `require_api_key=True`.
