# The Relay — System Architecture

This document describes the verified architecture of **The Relay**, derived directly from the repository source code.

---

## Architecture Diagram

```mermaid
flowchart TD
    %% External Inputs & Services
    UserPDFs(["User PDF Directory"])
    EnvFile(["Environment / .env"])
    UserQuery(["Caller / User Query"])
    GroqAPI(["Groq Cloud API"])

    %% 1. Offline PDF Indexing
    subgraph Indexing["1. Offline PDF Indexing (Build-Time CLI)"]
        direction TB
        BuildCLI["build_index.py\n(CLI: python -m src.retrieval.build_index)"]
        Extractor["PDFExtractor\n(src/retrieval/extractor.py · PyMuPDF)"]
        Chunker["PageAwareChunker\n(src/retrieval/chunker.py)"]
        Tokenizer["SimpleTokenizer\n(src/retrieval/tokenizer.py)"]
        BuildIndexer["BM25Index.build()\n(src/retrieval/indexer.py · rank-bm25)"]
        RetModels["Retrieval Models\n(src/retrieval/models.py)"]

        UserPDFs --> BuildCLI
        BuildCLI -- "1. extract_document()" --> Extractor
        BuildCLI -- "2. chunk_document()" --> Chunker
        BuildCLI -- "3. build()" --> BuildIndexer
        Extractor --> RetModels
        Chunker --> RetModels
        Chunker --> Tokenizer
        BuildIndexer --> Tokenizer
    end

    %% Shared Persisted Index Artifact
    IndexFile[("Persisted BM25 Index JSON\n(default: data/processed/index_B.json)")]
    BuildIndexer -- "save()" --> IndexFile

    %% 2. Runtime Grounded QA Pipeline
    subgraph Runtime["2. Runtime Grounded QA Pipeline (src/pipeline & src/retrieval/tool.py)"]
        direction TB
        Orchestrator["AgenticRAGPipeline\n(src/pipeline/orchestrator.py · run / run_stream)"]
        Stage1["Stage 1: QueryAnalyzer\n(src/pipeline/analyzer.py)"]
        Stage2["Stage 2: RetrievalTool\n(src/retrieval/tool.py)"]
        LoadedIndex["Loaded BM25Index Instance\n(in-memory search())"]
        Stage3["Stage 3: EvidenceAssessor\n(src/pipeline/assessor.py)"]
        Refusal["Local Refusal\n(0 LLM tokens)"]
        Stage4Prompts["Stage 4a: Prompt Builders\n(src/pipeline/prompts.py)"]
        Stage5["Stage 5: CitationValidator\n(src/pipeline/validator.py)"]
        PipeResult["PipelineResult\n(src/pipeline/models.py)"]

        UserQuery --> Orchestrator
        Orchestrator -- "1. analyze()" --> Stage1
        Stage1 -- "primary / refined query" --> Stage2
        Stage2 -- "search()" --> LoadedIndex
        LoadedIndex -- "ranked chunks / search results" --> Stage2
        Stage2 -- "RetrievalToolResult" --> Stage3
        Stage3 -- "Insufficient + attempts < max\n(retry with refined query)" --> Stage2
        Stage3 -- "Insufficient (max attempts)" --> Refusal
        Refusal --> PipeResult
        Stage3 -- "Sufficient evidence" --> Orchestrator
        Orchestrator -- "4a. build prompts" --> Stage4Prompts
        Stage4Prompts -- "formatted messages" --> Orchestrator
        Orchestrator -- "5. validate(generated response, retrieved evidence)" --> Stage5
        Stage5 --> PipeResult
    end

    IndexFile -. "BM25Index.load()" .-> LoadedIndex

    %% 3. Configuration & Live Inference
    subgraph Inference["3. Configuration & Live Inference (src/relay & src/providers)"]
        direction TB
        Config["RelayConfig / load_config\n(src/relay/config.py · python-dotenv)"]
        GroqProv["GroqProvider (Default Live Provider)\n(src/providers/groq_client.py)"]
        Retry["RetryPolicy & Sanitizer\n(src/providers/retry.py)"]
        ProvModels["LLMResponse / StreamChunk\n(src/providers/models.py)"]

        EnvFile --> Config
        Config -- "supplies config" --> GroqProv
        GroqProv --> Retry
        GroqProv --> ProvModels
        GroqProv --> GroqAPI
    end

    %% 4. Offline Testing & Serving Simulation
    subgraph Simulation["4. Offline Testing & Serving Simulation (src/simulation)"]
        direction TB
        Runner["ConcurrencyBenchmarkRunner\n(src/simulation/concurrency_runner.py · asyncio)"]
        FaultInj["Fault Injection Scenarios\n(src/simulation/fault_injector.py)"]
        SimProv["SimulatedServingProvider (Optional Offline Provider)\n(src/simulation/mock_provider.py)"]
        SimModels["Simulation Models\n(src/simulation/models.py)"]
        Profiler["ResourceProfiler\n(src/simulation/resource_profiler.py · psutil)"]

        Runner --> SimModels
        FaultInj -- "configures faults" --> SimProv
        SimProv --> Retry
        SimProv --> ProvModels
    end

    %% Provider Injection & Orchestrated Invocation
    GroqProv -- "default provider" --> Orchestrator
    SimProv -. "injected optional provider" .-> Orchestrator
    Orchestrator -- "4b. complete() / stream() (default)" --> GroqProv
    GroqProv -- "LLMResponse / StreamChunk" --> Orchestrator
    Orchestrator -. "4b. complete() / stream() (injected)" .-> SimProv
    SimProv -. "simulated LLMResponse / StreamChunk" .-> Orchestrator
    Runner -- "run_stream()" --> Orchestrator
    FaultInj -- "run()" --> Orchestrator
    Profiler -. "profiles BM25Index" .-> LoadedIndex
```

---

## Architecture Layers

### 1. Offline PDF Indexing (Build-Time CLI)
`src/retrieval/build_index.py` provides the build-time CLI (`python -m src.retrieval.build_index`) that reads a user-supplied PDF directory, extracts 1-indexed page text using `PDFExtractor` (`pymupdf`), partitions text into token-bounded overlapping chunks using `PageAwareChunker` and `SimpleTokenizer`, builds a `BM25Index` (`rank-bm25`, with a Lucene non-negative IDF fallback when corpus size $< 3$), and writes the serialized index JSON (default `data/processed/index_B.json`).

### 2. Runtime Grounded QA Pipeline
`AgenticRAGPipeline` (`src/pipeline/orchestrator.py`) executes five sequential stages for `run()` and `run_stream()`:
1. **Query Analysis (`QueryAnalyzer`):** Extracts technical keywords, infers question type, and constructs primary and refined queries.
2. **Retrieval (`RetrievalTool`):** Loads the persisted `BM25Index` (or uses an injected in-memory index) and retrieves top-$k$ chunks with optional bigram/proximity re-ranking.
3. **Evidence Assessment (`EvidenceAssessor`):** Checks passage count, top BM25 score (`min_top_score=12.0`), and keyword overlap (`min_lexical_overlap=0.50`). If insufficient and attempts remain (`max_retrieval_attempts=2`), it retries Stage 2 with the refined query; otherwise it emits a local refusal without calling an LLM.
4. **Prompt Construction & Generation (`prompts.py` + Provider):** Formats retrieved evidence with page provenance and invokes either `GroqProvider` (default live provider) or an injected `SimulatedServingProvider`.
5. **Citation Validation (`CitationValidator`):** Verifies bracketed `[Title/ID, Page X]` citations and numerical/lexical support against the retrieved chunks before returning `PipelineResult`.

### 3. Configuration & Live Inference
`src/relay/config.py` loads `GROQ_API_KEY` and `GROQ_MODEL` (default `llama-3.3-70b-versatile`) from `.env` or environment variables, rejects placeholders, and masks keys in string representations. `GroqProvider` (`src/providers/groq_client.py`) wraps the `groq` SDK with `RetryPolicy` (`src/providers/retry.py`) for `Retry-After` handling, exponential backoff, and credential sanitization.

### 4. Offline Testing & Serving Simulation
`src/simulation/` provides non-production testing tools that operate offline without calling the Groq API:
- `SimulatedServingProvider` (`mock_provider.py`) models TTFT, inter-token streaming delays, TPM/RPM/daily token budgets, and fault injection (`HTTP_401`, `HTTP_429`, timeouts) while reusing `RetryPolicy` and `LLMResponse`/`StreamChunk`.
- `ConcurrencyBenchmarkRunner` (`concurrency_runner.py`) drives bounded-queue `asyncio` workloads through `AgenticRAGPipeline.run_stream()`.
- `fault_injector.py` executes scripted failure scenarios against `AgenticRAGPipeline`, and `resource_profiler.py` measures `BM25Index` build and search resource usage via `psutil`.
