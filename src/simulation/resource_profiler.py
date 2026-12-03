"""Resource and memory profiling across retrieval configurations and execution paths."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List
import psutil

from src.retrieval.indexer import BM25Index


class ResourceProfiler:
    """Profiles memory (RSS), CPU utilization, and index loading performance."""

    def __init__(self) -> None:
        self.process = psutil.Process(os.getpid())

    def get_memory_rss_mb(self) -> float:
        """Get current process Resident Set Size (RSS) in MB."""
        return round(self.process.memory_info().rss / (1024.0 * 1024.0), 2)

    def get_cpu_percent(self) -> float:
        """Sample CPU utilization percentage."""
        return self.process.cpu_percent(interval=0.05)

    def profile_all_indexes(self, processed_dir: Path) -> Dict[str, Any]:
        """Profile index loading times, memory impact, and chunk sizes for Configs A, B, C."""
        results = {}

        for cfg_name in ["A", "B", "C"]:
            path = processed_dir / f"index_{cfg_name}.json"
            if not path.is_file():
                continue

            mem_before = self.get_memory_rss_mb()
            t0 = time.perf_counter()
            index = BM25Index.load(path)
            load_time_ms = (time.perf_counter() - t0) * 1000.0
            mem_after = self.get_memory_rss_mb()

            # Benchmark retrieval latency for 20 sample queries
            sample_queries = [
                "Scaled Dot-Product Attention",
                "Moshi real-time latency",
                "Dynamic chunking H-Net DNA",
                "BLEU translation evaluation",
                "Mimi neural audio codec",
            ] * 4

            t_ret_start = time.perf_counter()
            for q in sample_queries:
                index.search(q, top_k=4)
            ret_duration_ms = (time.perf_counter() - t_ret_start) * 1000.0
            avg_ret_ms = ret_duration_ms / len(sample_queries)

            results[f"Config_{cfg_name}"] = {
                "chunk_size_tokens": index.config.chunk_size_tokens,
                "overlap_tokens": index.config.overlap_tokens,
                "total_chunks": len(index.chunks),
                "index_load_time_ms": round(load_time_ms, 2),
                "memory_before_mb": mem_before,
                "memory_after_mb": mem_after,
                "memory_delta_mb": round(mem_after - mem_before, 2),
                "avg_retrieval_latency_ms": round(avg_ret_ms, 3),
            }

        return results

