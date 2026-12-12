"""
benchmarks.py — Empirical investigations for pi-SEARCH:
  1. Streaming pi-generator complexity & memory comparison (BBP, Bellard, Spigot, Chudnovsky)
  2. Incremental pattern matching scaling (KMP, Aho-Corasick, Rabin-Karp, BMH) verifying M(L) = O(L)
  3. Codec compression & 16^L feasibility boundaries
  4. Substrate Shannon entropy, uniformity, and noise-rejection verification
"""

from __future__ import annotations

import math
import time
import tracemalloc
from dataclasses import dataclass
from typing import Dict, List, Sequence

from .codec import CODECS
from .matchers import (
    StreamingAhoCorasick,
    StreamingBMH,
    StreamingKMP,
    StreamingRabinKarp,
    create_matcher,
)
from .pi_engine import extract_hex, stream_hex


@dataclass
class GeneratorBenchmarkRow:
    backend: str
    digits: int
    elapsed_ms: float
    digits_per_sec: float
    peak_python_kb: float
    asymptotic_generator_space: str


@dataclass
class MatcherBenchmarkRow:
    algorithm: str
    pattern_len: int
    digits_scanned: int
    elapsed_ms: float
    comparisons: int
    matches: int
    matcher_state_bytes: int


@dataclass
class CodecBenchmarkRow:
    codec: str
    raw_bytes: int
    encoded_hex_len: int
    compression_ratio: float
    expected_contiguous_distance_log10: float
    chunks_4hex: int
    roundtrip_ok: bool


def benchmark_generators(digits_bbp: int = 4096, digits_fast: int = 50_000) -> List[GeneratorBenchmarkRow]:
    rows: List[GeneratorBenchmarkRow] = []
    specs = [
        ("bbp", digits_bbp, "O(1)"),
        ("bellard", digits_bbp, "O(1)"),
        ("spigot", digits_bbp, "O(N)"),
        ("chudnovsky", digits_fast, "O(N) transient, streamed O(chunk)"),
    ]
    for backend, n, space_desc in specs:
        tracemalloc.start()
        t0 = time.perf_counter()
        count = 0
        for ch in stream_hex(n, backend=backend, chunk_size=1024):
            count += len(ch)
        dt = (time.perf_counter() - t0) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        dps = count / max(1e-6, dt / 1000.0)
        rows.append(
            GeneratorBenchmarkRow(
                backend=backend,
                digits=count,
                elapsed_ms=dt,
                digits_per_sec=dps,
                peak_python_kb=peak / 1024.0,
                asymptotic_generator_space=space_desc,
            )
        )
    return rows


def benchmark_matchers(stream_digits: int = 50_000) -> List[MatcherBenchmarkRow]:
    # Pre-stream chunks into a small list ONLY for the matcher-isolation benchmark
    # so all 4 matchers process identical digit streams fairly without generator overhead.
    chunks = list(stream_hex(stream_digits, backend="chudnovsky", chunk_size=4096))
    full_prefix = "".join(chunks[:1])
    rows: List[MatcherBenchmarkRow] = []

    for L in (4, 8, 16, 32, 64):
        # Embed a guaranteed real slice from position ~1000 of the stream
        pattern = full_prefix[100 : 100 + L]
        for algo in ("kmp", "rabin-karp", "bmh", "aho-corasick"):
            tracemalloc.start()
            matcher = create_matcher(algo, pattern, stop_on_first=False)
            t0 = time.perf_counter()
            for ch in chunks:
                matcher.feed(ch)
            dt = (time.perf_counter() - t0) * 1000.0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            st = matcher.stats()
            rows.append(
                MatcherBenchmarkRow(
                    algorithm=st.algorithm,
                    pattern_len=L,
                    digits_scanned=st.digits_processed,
                    elapsed_ms=dt,
                    comparisons=st.comparisons,
                    matches=st.matches_found,
                    matcher_state_bytes=max(st.estimated_state_bytes, peak),
                )
            )
    return rows


def benchmark_codecs(
    sample_text: str = (
        "Washington, D.C. is the capital of the United States, "
        "located on the East Coast, between Maryland and Virginia."
    ),
) -> List[CodecBenchmarkRow]:
    raw_len = len(sample_text.encode("utf-8"))
    rows: List[CodecBenchmarkRow] = []
    for name, codec in CODECS.items():
        hx = codec.encode(sample_text)
        dec = codec.decode(hx)
        L = len(hx)
        # log10(16^L) = L * log10(16)
        log10_ep = L * math.log10(16.0)
        rows.append(
            CodecBenchmarkRow(
                codec=name,
                raw_bytes=raw_len,
                encoded_hex_len=L,
                compression_ratio=(L / 2.0) / raw_len,
                expected_contiguous_distance_log10=log10_ep,
                chunks_4hex=(L + 3) // 4,
                roundtrip_ok=(dec == sample_text),
            )
        )
    return rows


def benchmark_bbp_arbitrary_jumps(positions: Sequence[int] = (1, 1_000, 100_000, 1_000_000)) -> List[Dict[str, object]]:
    results = []
    for pos in positions:
        t0 = time.perf_counter()
        hx_bel = extract_hex(pos, 12, algo="bellard")
        dt_bel = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        hx_bbp = extract_hex(pos, 12, algo="bbp")
        dt_bbp = (time.perf_counter() - t0) * 1000.0
        results.append(
            {
                "position": pos,
                "hex12": hx_bel,
                "bbp_bellard_agree": hx_bel == hx_bbp,
                "bellard_ms": round(dt_bel, 2),
                "bbp_ms": round(dt_bbp, 2),
            }
        )
    return results
