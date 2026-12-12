"""Tests for incremental O(L) streaming pattern matchers."""

import tracemalloc

from pi_search.matchers import (
    StreamingAhoCorasick,
    StreamingBMH,
    StreamingKMP,
    StreamingRabinKarp,
    create_matcher,
    stream_find_first,
)
from pi_search.pi_engine import stream_hex


def _naive_all_positions(haystack: str, needle: str) -> list[int]:
    out = []
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx < 0:
            break
        out.append(idx + 1)  # 1-based
        start = idx + 1
    return out


def test_all_matchers_exact_on_chunk_boundaries():
    pi_10k = "".join(stream_hex(10_000, backend="chudnovsky", chunk_size=4096))
    # Overlapping & repeating patterns + real slices from pi
    patterns = [
        "243f",
        "8885",
        pi_10k[500:506],
        pi_10k[4094:4102],  # crosses 4096 chunk boundary
        "aaaa",             # self-overlapping pattern
    ]
    for pat in patterns:
        expected = _naive_all_positions(pi_10k, pat)
        for algo in ("kmp", "rabin-karp", "bmh", "aho-corasick"):
            for chunk_sz in (1, 3, 7, 64, 4096):
                matcher = create_matcher(algo, pat, stop_on_first=False)
                got = []
                for i in range(0, len(pi_10k), chunk_sz):
                    got.extend(ev.position for ev in matcher.feed(pi_10k[i : i + chunk_sz]))
                assert got == expected, f"Failed algo={algo}, chunk_sz={chunk_sz}, pat={pat}"

                # stop_on_first returns min position
                first_pos, _ = stream_find_first(
                    (pi_10k[i : i + chunk_sz] for i in range(0, len(pi_10k), chunk_sz)),
                    pat,
                    algorithm=algo,
                )
                assert first_pos == (expected[0] if expected else None)


def test_aho_corasick_multi_pattern_single_pass():
    pi_5k = "".join(stream_hex(5_000, backend="chudnovsky", chunk_size=2048))
    pats = [pi_5k[10:15], pi_5k[500:506], pi_5k[3000:3004], "ffffff"]
    ac = StreamingAhoCorasick(pats, stop_when_all_found=False)
    for i in range(0, len(pi_5k), 13):
        ac.feed(pi_5k[i : i + 13])

    for p in pats[:3]:
        assert p in ac.first_positions
        assert ac.first_positions[p] == pi_5k.find(p) + 1


def test_kmp_memory_independent_of_stream_length():
    # Verify KMP state size is O(L), invariant between 10k and 40k streamed digits
    pattern = "243f6a8885a308d3"
    m1 = StreamingKMP(pattern)
    for ch in stream_hex(10_000, backend="chudnovsky", chunk_size=2048):
        m1.feed(ch)

    m2 = StreamingKMP(pattern)
    for ch in stream_hex(40_000, backend="chudnovsky", chunk_size=2048):
        m2.feed(ch)

    assert m1.stats().estimated_state_bytes == m2.stats().estimated_state_bytes
    assert m1.stats().estimated_state_bytes < 512
