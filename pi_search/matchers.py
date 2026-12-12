"""
Incremental streaming pattern-matching algorithms achieving M(L) = O(L) memory.

All matchers consume hexadecimal chunks sequentially from a streaming pi_16
generator without retaining prior stream history. Positions are 1-based
matching pi_16 = 3.d_1 d_2 d_3 ...
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass
class MatchEvent:
    pattern: str
    position: int  # 1-based start position in pi_16
    pattern_index: int = 0


@dataclass
class MatchStats:
    algorithm: str
    pattern_lengths: List[int]
    digits_processed: int = 0
    comparisons: int = 0
    hash_hits: int = 0
    matches_found: int = 0
    estimated_state_bytes: int = 0


class StreamingMatcher:
    """Base protocol for incremental O(L) streaming pattern matchers."""

    name: str = "base"

    def feed(self, chunk: str) -> List[MatchEvent]:
        raise NotImplementedError

    def stats(self) -> MatchStats:
        raise NotImplementedError


class StreamingKMP(StreamingMatcher):
    """
    Knuth-Morris-Pratt incremental matcher.
    Space complexity: O(L) for the pattern and LPS (failure) array.
    """

    name = "KMP"

    def __init__(self, pattern: str, stop_on_first: bool = False) -> None:
        if not pattern:
            raise ValueError("Pattern must be non-empty")
        self.pattern = pattern.lower()
        self.length = len(self.pattern)
        self.stop_on_first = stop_on_first
        self.lps = self._build_lps(self.pattern)
        self.q = 0
        self.digits_processed = 0
        self.comparisons = 0
        self.matches: List[MatchEvent] = []
        self._done = False

    @staticmethod
    def _build_lps(pattern: str) -> List[int]:
        lps = [0] * len(pattern)
        k = 0
        for i in range(1, len(pattern)):
            while k > 0 and pattern[k] != pattern[i]:
                k = lps[k - 1]
            if pattern[k] == pattern[i]:
                k += 1
            lps[i] = k
        return lps

    def feed(self, chunk: str) -> List[MatchEvent]:
        if self._done:
            return []
        found: List[MatchEvent] = []
        pat = self.pattern
        lps = self.lps
        m = self.length
        q = self.q
        pos_base = self.digits_processed

        for idx, ch in enumerate(chunk):
            while q > 0 and pat[q] != ch:
                self.comparisons += 1
                q = lps[q - 1]
            self.comparisons += 1
            if pat[q] == ch:
                q += 1
            if q == m:
                start_pos = pos_base + idx - m + 2  # 1-based
                ev = MatchEvent(pattern=pat, position=start_pos, pattern_index=0)
                found.append(ev)
                self.matches.append(ev)
                if self.stop_on_first:
                    self.digits_processed += idx + 1
                    self.q = lps[q - 1]
                    self._done = True
                    return found
                q = lps[q - 1]

        self.q = q
        self.digits_processed += len(chunk)
        return found

    def stats(self) -> MatchStats:
        # 8 bytes per int in LPS + ~1 byte per char + scalar overhead
        state_bytes = len(self.lps) * 8 + len(self.pattern)
        return MatchStats(
            algorithm=self.name,
            pattern_lengths=[self.length],
            digits_processed=self.digits_processed,
            comparisons=self.comparisons,
            matches_found=len(self.matches),
            estimated_state_bytes=state_bytes,
        )


@dataclass
class _ACNode:
    children: Dict[str, int] = field(default_factory=dict)
    fail: int = 0
    outputs: List[Tuple[int, str]] = field(default_factory=list)


class StreamingAhoCorasick(StreamingMatcher):
    """
    Aho-Corasick multi-pattern incremental automaton.
    Space complexity: O(sum |P_i|) across all patterns; independent of stream size N.
    Matches all target patterns simultaneously in one pass over pi_16.
    """

    name = "Aho-Corasick"

    def __init__(self, patterns: Sequence[str], stop_when_all_found: bool = False) -> None:
        cleaned = [p.lower() for p in patterns if p]
        if not cleaned:
            raise ValueError("At least one non-empty pattern is required")
        self.patterns = cleaned
        self.stop_when_all_found = stop_when_all_found
        self.nodes: List[_ACNode] = [_ACNode()]
        self._build_trie()
        self._build_failures()
        self.state = 0
        self.digits_processed = 0
        self.comparisons = 0
        self.matches: List[MatchEvent] = []
        self.first_positions: Dict[str, int] = {}
        self._done = False

    def _build_trie(self) -> None:
        for idx, pat in enumerate(self.patterns):
            cur = 0
            for ch in pat:
                nxt = self.nodes[cur].children.get(ch)
                if nxt is None:
                    nxt = len(self.nodes)
                    self.nodes[cur].children[ch] = nxt
                    self.nodes.append(_ACNode())
                cur = nxt
            self.nodes[cur].outputs.append((idx, pat))

    def _build_failures(self) -> None:
        queue: deque[int] = deque()
        for ch, child in self.nodes[0].children.items():
            self.nodes[child].fail = 0
            queue.append(child)

        while queue:
            u = queue.popleft()
            for ch, v in self.nodes[u].children.items():
                f = self.nodes[u].fail
                while f > 0 and ch not in self.nodes[f].children:
                    f = self.nodes[f].fail
                self.nodes[v].fail = self.nodes[f].children.get(ch, 0)
                if self.nodes[self.nodes[v].fail].outputs:
                    self.nodes[v].outputs.extend(self.nodes[self.nodes[v].fail].outputs)
                queue.append(v)

    def feed(self, chunk: str) -> List[MatchEvent]:
        if self._done:
            return []
        found: List[MatchEvent] = []
        nodes = self.nodes
        state = self.state
        pos_base = self.digits_processed
        target_unique = len(set(self.patterns))

        for idx, ch in enumerate(chunk):
            while state > 0 and ch not in nodes[state].children:
                self.comparisons += 1
                state = nodes[state].fail
            self.comparisons += 1
            state = nodes[state].children.get(ch, 0)
            if nodes[state].outputs:
                end_pos = pos_base + idx + 1  # 1-based end index
                for pat_idx, pat in nodes[state].outputs:
                    start_pos = end_pos - len(pat) + 1
                    ev = MatchEvent(pattern=pat, position=start_pos, pattern_index=pat_idx)
                    found.append(ev)
                    self.matches.append(ev)
                    if pat not in self.first_positions:
                        self.first_positions[pat] = start_pos
                if self.stop_when_all_found and len(self.first_positions) >= target_unique:
                    self.digits_processed += idx + 1
                    self.state = state
                    self._done = True
                    return found

        self.state = state
        self.digits_processed += len(chunk)
        return found

    def stats(self) -> MatchStats:
        return MatchStats(
            algorithm=self.name,
            pattern_lengths=[len(p) for p in self.patterns],
            digits_processed=self.digits_processed,
            comparisons=self.comparisons,
            matches_found=len(self.matches),
            estimated_state_bytes=len(self.nodes) * 128,
        )


class StreamingRabinKarp(StreamingMatcher):
    """
    Incremental rolling-hash Rabin-Karp matcher over a hex stream.
    Maintains an O(L) ring buffer for exact match verification against collisions.
    """

    name = "Rabin-Karp"
    _MOD = 2305843009213693951  # 2^61 - 1 Mersenne prime
    _BASE = 16

    def __init__(self, pattern: str, stop_on_first: bool = False) -> None:
        if not pattern:
            raise ValueError("Pattern must be non-empty")
        self.pattern = pattern.lower()
        self.length = len(self.pattern)
        self.stop_on_first = stop_on_first
        self._ring: deque[str] = deque(maxlen=self.length)
        self._target_hash = 0
        self._cur_hash = 0
        self._high_pow = pow(self._BASE, self.length - 1, self._MOD)
        for ch in self.pattern:
            self._target_hash = (self._target_hash * self._BASE + int(ch, 16)) % self._MOD

        self.digits_processed = 0
        self.comparisons = 0
        self.hash_hits = 0
        self.matches: List[MatchEvent] = []
        self._done = False

    def feed(self, chunk: str) -> List[MatchEvent]:
        if self._done:
            return []
        found: List[MatchEvent] = []
        m = self.length
        mod = self._MOD
        ring = self._ring

        for idx, ch in enumerate(chunk):
            val = int(ch, 16)
            if len(ring) == m:
                oldest = int(ring[0], 16)
                self._cur_hash = (self._cur_hash - oldest * self._high_pow) % mod
            ring.append(ch)
            self._cur_hash = (self._cur_hash * self._BASE + val) % mod
            self.comparisons += 1

            if len(ring) == m and self._cur_hash == self._target_hash:
                self.hash_hits += 1
                self.comparisons += m
                if "".join(ring) == self.pattern:
                    start_pos = self.digits_processed + idx - m + 2
                    ev = MatchEvent(pattern=self.pattern, position=start_pos, pattern_index=0)
                    found.append(ev)
                    self.matches.append(ev)
                    if self.stop_on_first:
                        self.digits_processed += idx + 1
                        self._done = True
                        return found

        self.digits_processed += len(chunk)
        return found

    def stats(self) -> MatchStats:
        return MatchStats(
            algorithm=self.name,
            pattern_lengths=[self.length],
            digits_processed=self.digits_processed,
            comparisons=self.comparisons,
            hash_hits=self.hash_hits,
            matches_found=len(self.matches),
            estimated_state_bytes=self.length * 8 + 64,
        )


class StreamingBMH(StreamingMatcher):
    """
    Incremental Boyer-Moore-Horspool matcher operating over a bounded O(L) sliding block.
    Retains only a small tail window of size L-1 across chunks -> O(L) memory.
    """

    name = "Boyer-Moore-Horspool"

    def __init__(self, pattern: str, stop_on_first: bool = False) -> None:
        if not pattern:
            raise ValueError("Pattern must be non-empty")
        self.pattern = pattern.lower()
        self.length = len(self.pattern)
        self.stop_on_first = stop_on_first
        self.bad_shift: Dict[str, int] = {ch: self.length for ch in "0123456789abcdef"}
        for i in range(self.length - 1):
            self.bad_shift[self.pattern[i]] = self.length - 1 - i
        self._tail = ""
        self.digits_processed = 0
        self.comparisons = 0
        self.matches: List[MatchEvent] = []
        self._done = False

    def feed(self, chunk: str) -> List[MatchEvent]:
        if self._done or not chunk:
            return []
        found: List[MatchEvent] = []
        m = self.length
        pat = self.pattern
        # Combine at most (m - 1) tail digits with current chunk; discard tail afterward -> O(L + |chunk|)
        window = self._tail + chunk
        base_pos = self.digits_processed - len(self._tail)  # 0-based stream offset of window[0]
        n = len(window)
        i = 0
        while i <= n - m:
            j = m - 1
            while j >= 0:
                self.comparisons += 1
                if window[i + j] != pat[j]:
                    break
                j -= 1
            if j < 0:
                start_pos = base_pos + i + 1  # 1-based
                ev = MatchEvent(pattern=pat, position=start_pos, pattern_index=0)
                found.append(ev)
                self.matches.append(ev)
                if self.stop_on_first:
                    self.digits_processed += len(chunk)
                    self._tail = ""
                    self._done = True
                    return found
                i += 1
            else:
                shift = self.bad_shift.get(window[i + m - 1], m)
                i += shift

        self.digits_processed += len(chunk)
        keep = m - 1
        self._tail = window[-keep:] if keep > 0 else ""
        return found

    def stats(self) -> MatchStats:
        return MatchStats(
            algorithm=self.name,
            pattern_lengths=[self.length],
            digits_processed=self.digits_processed,
            comparisons=self.comparisons,
            matches_found=len(self.matches),
            estimated_state_bytes=len(self.pattern) * 2 + 128,
        )


def create_matcher(algorithm: str, pattern: str, stop_on_first: bool = False) -> StreamingMatcher:
    key = algorithm.lower().strip()
    if key == "kmp":
        return StreamingKMP(pattern, stop_on_first=stop_on_first)
    if key in ("rabin-karp", "rk", "rabin_karp"):
        return StreamingRabinKarp(pattern, stop_on_first=stop_on_first)
    if key in ("bmh", "boyer-moore-horspool"):
        return StreamingBMH(pattern, stop_on_first=stop_on_first)
    if key in ("aho-corasick", "ac"):
        return StreamingAhoCorasick([pattern], stop_when_all_found=stop_on_first)
    raise ValueError(f"Unknown matcher algorithm: {algorithm}")


def stream_find_first(
    stream: Iterable[str],
    pattern: str,
    algorithm: str = "kmp",
) -> Tuple[Optional[int], MatchStats]:
    """Find P(X) = min {n : pi_16[n:n+L] = E(X)} in O(L) matcher memory."""
    matcher = create_matcher(algorithm, pattern, stop_on_first=True)
    for chunk in stream:
        hits = matcher.feed(chunk)
        if hits:
            return hits[0].position, matcher.stats()
    return None, matcher.stats()
