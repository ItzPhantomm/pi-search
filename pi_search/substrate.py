"""
substrate.py — Investigation & execution of pi_16 across four computational paradigms:

1. Address Space: Deterministic canonical coordinates P(atom) via streaming matchers + BBP.
2. Computational Medium: Algebraic digit-window operators (stride, XOR-fold, affine, reverse)
   extracting structured relational triples from local neighborhoods in pi_16.
3. Query-Transformed Substrate: Deterministic query-keyed invertible nibble transformations
   T_Q^(m)(pi_16) expanding orthogonal sampling trials in O(1) extra memory, plus Shannon
   entropy & chi-square uniformity auditing.
4. Relational & Blind Text Discovery: Emits checksum-valid candidate (Entity, Relation, Object)
   triples and blind subword tokens directly from pi_16 WITHOUT consulting any factual oracle.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .codec import get_codec
from .lexicon import (
    CONCEPT_BY_CODE,
    CONCEPT_BY_ID,
    ConceptEntry,
    decode_triple,
    get_concept_hex,
)
from .matchers import StreamingAhoCorasick, StreamingKMP
from .pi_engine import extract_hex, stream_hex, verify_pi_slice
from .query import StructuredQuery


@dataclass
class WitnessCoord:
    """One distinct occurrence of a discovered triple in pi_16."""

    position: int
    channel: str
    operator: str
    raw_pi_hex: str
    bbp_verified: bool = False


@dataclass
class SubstrateCandidate:
    """A candidate relational fact or text atom genuinely extracted from pi_16."""

    subject: str
    relation: str
    obj: str
    obj_label: str
    obj_type: str
    position: int               # 1-based anchor position in pi_16
    span_length: int            # Number of raw pi_16 hex digits read
    raw_pi_hex: str             # Actual pi_16[position : position + span_length]
    derived_hex: str            # 6-hex-digit triple after (channel, operator)
    channel: str                # "direct" or "T_Q[m]"
    operator: str               # "contiguous", "stride_2", "xor_fold", etc.
    bbp_verified: bool = False  # Confirmed via O(1)-memory BBP/Bellard re-extraction
    provenance_mode: str = "blind_pi_triple"
    retrieval_integrity: float = 1.0  # R in [0, 1]
    decoding_integrity: float = 1.0   # D in [0, 1]
    occurrence_count: int = 1
    z_score: float = 0.0
    witnesses: List[WitnessCoord] = field(default_factory=list)


@dataclass
class TextDiscovery:
    """Short linguistic token discovered blindly in raw pi_16 stream."""

    text: str
    codec: str
    position: int
    raw_hex: str
    bbp_verified: bool = False


@dataclass
class RawPiFragment:
    """Raw text decoded directly from pi_16 digits with ZERO vocabulary / dictionary."""

    text: str
    codec: str
    position: int
    raw_hex: str
    bbp_verified: bool = False


@dataclass
class SubstrateStats:
    digits_scanned: int
    channels_evaluated: int
    effective_trials: int
    anchor_hits: int
    checksum_passed: int
    unique_triples_discovered: int
    shannon_entropy_bits: float
    transformed_entropy_bits: float
    chi_square_uniformity: float


def _shannon_entropy(counts: Sequence[int], total: int) -> float:
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return h


def _chi_square_16(counts: Sequence[int], total: int) -> float:
    if total <= 0:
        return 0.0
    expected = total / 16.0
    return sum(((c - expected) ** 2) / expected for c in counts)


# Invertible affine multipliers mod 16 (coprime to 16)
_ODD_MULTS = (1, 3, 5, 7, 9, 11, 13, 15)


class QueryChannelSpec:
    """
    Invertible per-position nibble transformation T_Q^(m) derived deterministically from Q.
      - m == 0: identity ("direct")
      - m >= 1: T(nib, pos) = (a_m * nib + k_q[(pos + m) % 64]) & 0xF   (bijective in F_16/Z_16)
    """

    def __init__(self, channel_idx: int, key_nibbles: List[int]) -> None:
        self.idx = channel_idx
        self.key = key_nibbles
        self.name = "direct" if channel_idx == 0 else f"T_Q[{channel_idx}]"
        if channel_idx == 0:
            self.a = 1
            self.a_inv = 1
            self.is_direct = True
        else:
            self.a = _ODD_MULTS[(channel_idx // 8) % len(_ODD_MULTS)]
            self.a_inv = pow(self.a, -1, 16)
            self.is_direct = False

        # Precompute 64 x 16 forward lookup table (4 KB total) for fast inner-loop indexing
        self.fwd_table: List[Tuple[int, ...]] = []
        for phase in range(64):
            pos_1based = phase + 1
            if self.is_direct:
                self.fwd_table.append(tuple(range(16)))
            else:
                k = self.key[(pos_1based + self.idx) & 63]
                a = self.a
                self.fwd_table.append(tuple((a * x + k) & 0xF for x in range(16)))

    def forward_nibble(self, nib: int, pos_1based: int) -> int:
        return self.fwd_table[(pos_1based - 1) & 63][nib]

    def inverse_nibble(self, target_nib: int, pos_1based: int) -> int:
        if self.is_direct:
            return target_nib
        k = self.key[(pos_1based + self.idx) & 63]
        return (self.a_inv * (target_nib - k)) & 0xF


def build_query_channels(query: StructuredQuery, num_channels: int = 32) -> List[QueryChannelSpec]:
    digest = hashlib.sha256(query.as_tuple_str().encode("utf-8")).hexdigest()
    key_nibbles = [int(ch, 16) for ch in digest]
    return [QueryChannelSpec(m, key_nibbles) for m in range(max(1, num_channels))]


# Computational medium operators mapping a 14-nibble local window -> 6-hex candidate
def _extract_operator_candidates(w: List[int]) -> List[Tuple[str, int, List[int]]]:
    """
    Given a local transformed nibble window w[0..13] anchored so w[0:2] == EntityHex,
    derive candidate 6-nibble triples using multiple algebraic operators.
    Returns list of (operator_name, raw_span_len, nibbles_6).
    """
    out: List[Tuple[str, int, List[int]]] = []
    if len(w) >= 6:
        out.append(("contiguous", 6, w[0:6]))
        out.append(("reverse_tail", 6, [w[0], w[1], w[5], w[4], w[3], w[2]]))
        out.append(("affine_diff", 7, [
            w[0], w[1],
            (w[2] + w[3]) & 0xF,
            (w[3] + w[4]) & 0xF,
            (w[4] + w[5]) & 0xF,
            (w[5] + w[6]) & 0xF,
        ]))
    if len(w) >= 9:
        out.append(("stride_2", 9, [w[0], w[1], w[2], w[4], w[6], w[8]]))
    if len(w) >= 10:
        out.append(("xor_fold", 10, [
            w[0], w[1],
            w[2] ^ w[6],
            w[3] ^ w[7],
            w[4] ^ w[8],
            w[5] ^ w[9],
        ]))
    if len(w) >= 13:
        out.append(("stride_3", 13, [w[0], w[1], w[3], w[6], w[9], w[12]]))
    return out


# General common English 2-4 letter words for blind text-stream mining (no Q&A coupling)
_BLIND_ENGLISH_TOKENS = {
    "east", "west", "north", "south", "city", "land", "area", "zone", "line",
    "near", "home", "part", "side", "coast", "river", "star", "moon", "mars",
    "earth", "gold", "iron", "water", "time", "year", "life", "word", "book",
    "play", "code", "data", "link", "root", "node", "atom", "mass", "heat",
    "blue", "light", "wave", "form", "state", "usa", "uk", "dc", "ny", "va", "md",
}


class SubstrateEngine:
    """
    Executes streaming discovery over pi_16 under bounded O(L) sliding window state.
    """

    def discover(
        self,
        query: StructuredQuery,
        max_digits: int = 160_000,
        backend: str = "chudnovsky",
        num_channels: int = 32,
        verify_with_bbp: bool = True,
        extra_vocab_words: Sequence[str] = (),
    ) -> Tuple[
        List[SubstrateCandidate],
        List[TextDiscovery],
        List[TextDiscovery],
        List[RawPiFragment],
        Optional[int],
        SubstrateStats,
    ]:
        """
        Stream pi_16[1 : max_digits] and discover:
          1) Exact first direct coordinate P(Entity) in pi_16 (Address Space).
          2) Candidate relational triples (Entity, Relation, Object) via Computational Medium
             operators + Query-Transformed Substrate channels T_Q^(m).
          3) Short blind linguistic tokens & dynamic API vocab words via GeneralSubwordCodec.
          4) Raw zero-vocab printable text fragments decoded directly from pi_16 digits.
        """
        entity_hex, in_vocab = get_concept_hex(query.entity)
        e0 = int(entity_hex[0], 16)
        e1 = int(entity_hex[1], 16)

        channels = build_query_channels(query, num_channels=num_channels)
        # Precompute lookup: for phase r in 0..63 and raw nibble pair (p0, p1), which channels map to (e0, e1)?
        # Optimization: store phase_map[r][p0] -> list of (p1, channel_spec)
        phase_map: List[List[List[Tuple[int, QueryChannelSpec]]]] = [
            [[] for _ in range(16)] for _ in range(64)
        ]
        for r in range(64):
            pos_1based = r + 1
            for ch_spec in channels:
                req0 = ch_spec.inverse_nibble(e0, pos_1based)
                req1 = ch_spec.inverse_nibble(e1, pos_1based + 1)
                phase_map[r][req0].append((req1, ch_spec))

        # Track first direct occurrence of entity_hex via KMP (O(L) space)
        kmp_entity = StreamingKMP(entity_hex, stop_on_first=True)
        entity_first_pos: Optional[int] = None

        # Blind subword discovery via single-pass O(sum |P|) Aho-Corasick over encoded general tokens
        subword_codec = get_codec("subword")
        token_patterns: Dict[str, str] = {}
        for tok in _BLIND_ENGLISH_TOKENS:
            hx = subword_codec.encode(tok)
            if len(hx) >= 4:
                token_patterns[hx] = tok
        ac_text = StreamingAhoCorasick(list(token_patterns.keys()), stop_when_all_found=False)

        # Optional zero-disk dynamic online vocabulary matcher (O(sum |E(w)|) ephemeral RAM)
        api_patterns: Dict[str, str] = {}
        for w in extra_vocab_words:
            w_clean = w.strip().lower()
            if w_clean and w_clean not in _BLIND_ENGLISH_TOKENS:
                hx = subword_codec.encode(w_clean)
                if 4 <= len(hx) <= 12:
                    api_patterns[hx] = w_clean
        ac_api = StreamingAhoCorasick(list(api_patterns.keys()), stop_when_all_found=False) if api_patterns else None

        raw_counts = [0] * 16
        trans_counts = [0] * 16
        anchor_hits = 0
        checksum_passed = 0
        total_trials = 0

        # Deduplicate discovered triples by (relation, obj), keeping highest-integrity/direct first
        best_by_rel_obj: Dict[Tuple[str, str], SubstrateCandidate] = {}
        text_hits: Dict[str, TextDiscovery] = {}
        api_hits: Dict[str, TextDiscovery] = {}
        raw_pi_fragments: List[RawPiFragment] = []
        raw_seen_texts: set[str] = set()

        window_size = 14
        tail_chars = ""
        global_pos = 1  # 1-based position of current processing cursor

        ch1 = channels[1] if len(channels) > 1 else channels[0]
        ch1_a = ch1.a
        ch1_key = ch1.key
        ch1_idx = ch1.idx

        # Precompute char->int mapping for faster chunk conversion
        hex_lut = {c: int(c, 16) for c in "0123456789abcdef"}
        entity_code = CONCEPT_BY_ID[query.entity].code if query.entity in CONCEPT_BY_ID else None
        # Integer-keyed cache: (rel_id, obj_code) -> [r_score, pos, raw_span, ch_name, op_name, c2, c3, c4, c5, raw_pi_hex, count, witnesses]
        best_raw: Dict[Tuple[int, int], list] = {}
        from .lexicon import ID_TO_REL

        # We process digits up to len(buf) - window_size each chunk, keeping 13 tail chars -> O(1) memory!
        for chunk in stream_hex(max_digits=max_digits, backend=backend, chunk_size=8192):
            if entity_first_pos is None:
                hits = kmp_entity.feed(chunk)
                if hits:
                    entity_first_pos = hits[0].position

            if len(text_hits) < 24:
                for ev in ac_text.feed(chunk):
                    tok_text = token_patterns.get(ev.pattern)
                    if tok_text and tok_text not in text_hits:
                        dec = subword_codec.inspect_decode(ev.pattern)
                        if dec.valid and dec.canonical:
                            text_hits[tok_text] = TextDiscovery(
                                text=tok_text,
                                codec="subword",
                                position=ev.position,
                                raw_hex=ev.pattern,
                                bbp_verified=False,
                            )

            if ac_api is not None and len(api_hits) < 16:
                for ev in ac_api.feed(chunk):
                    w_txt = api_patterns.get(ev.pattern)
                    if w_txt and w_txt not in api_hits:
                        api_hits[w_txt] = TextDiscovery(
                            text=w_txt,
                            codec="subword(api-vocab)",
                            position=ev.position,
                            raw_hex=ev.pattern,
                            bbp_verified=False,
                        )

            for c in chunk:
                raw_counts[hex_lut[c]] += 1

            # Zero-vocab raw pi_16 decoding (samples raw printable subword/ASCII runs directly from pi)
            if len(raw_pi_fragments) < 6 and len(chunk) >= 16:
                for off in range(0, min(len(chunk) - 12, 2048), 12):
                    slice_hex = chunk[off : off + 12]
                    dec = subword_codec.inspect_decode(slice_hex)
                    if dec.valid and dec.text is not None:
                        cleaned = " ".join(dec.text.split())
                        if (
                            len(cleaned) >= 5
                            and all(ch.isalpha() or ch == " " for ch in cleaned)
                            and any(v in cleaned.lower() for v in "aeiou")
                            and cleaned not in raw_seen_texts
                        ):
                            raw_seen_texts.add(cleaned)
                            raw_pi_fragments.append(
                                RawPiFragment(
                                    text=cleaned,
                                    codec="raw-subword",
                                    position=global_pos + off,
                                    raw_hex=slice_hex,
                                    bbp_verified=False,
                                )
                            )
                            if len(raw_pi_fragments) >= 6:
                                break

            combined = tail_chars + chunk
            limit = len(combined) - window_size + 1
            if limit <= 0:
                tail_chars = combined
                continue

            nibs = [hex_lut[c] for c in combined]

            # Sample transformed entropy over first 32,768 digits (statistically representative, fast)
            if global_pos <= 32768:
                ch1_fwd = ch1.fwd_table
                for idx in range(limit):
                    trans_counts[ch1_fwd[(global_pos + idx - 1) & 63][nibs[idx]]] += 1

            e_xor = e0 ^ e1
            for idx in range(limit):
                pos = global_pos + idx  # 1-based position
                n0 = nibs[idx]
                phase = (pos - 1) & 63
                matches = phase_map[phase][n0]
                if not matches:
                    continue

                n1 = nibs[idx + 1]
                for req1, ch_spec in matches:
                    if n1 != req1:
                        continue
                    anchor_hits += 1
                    fwd = ch_spec.fwd_table
                    if ch_spec.is_direct:
                        w2 = nibs[idx + 2]
                        w3 = nibs[idx + 3]
                        w4 = nibs[idx + 4]
                        w5 = nibs[idx + 5]
                        w6 = nibs[idx + 6]
                        w7 = nibs[idx + 7]
                        w8 = nibs[idx + 8]
                        w9 = nibs[idx + 9]
                        w12 = nibs[idx + 12]
                    else:
                        w2 = fwd[(pos + 1) & 63][nibs[idx + 2]]
                        w3 = fwd[(pos + 2) & 63][nibs[idx + 3]]
                        w4 = fwd[(pos + 3) & 63][nibs[idx + 4]]
                        w5 = fwd[(pos + 4) & 63][nibs[idx + 5]]
                        w6 = fwd[(pos + 5) & 63][nibs[idx + 6]]
                        w7 = fwd[(pos + 6) & 63][nibs[idx + 7]]
                        w8 = fwd[(pos + 7) & 63][nibs[idx + 8]]
                        w9 = fwd[(pos + 8) & 63][nibs[idx + 9]]
                        w12 = fwd[(pos + 11) & 63][nibs[idx + 12]]

                    total_trials += 6
                    is_dir = ch_spec.is_direct
                    # Inline all 6 algebraic operators without list allocations
                    ops = (
                        ("contiguous", 6, w2, w3, w4, w5, 1.0 if is_dir else 0.93),
                        ("reverse_tail", 6, w5, w4, w3, w2, 0.96 if is_dir else 0.88),
                        ("affine_diff", 7, (w2 + w3) & 0xF, (w3 + w4) & 0xF, (w4 + w5) & 0xF, (w5 + w6) & 0xF, 0.96 if is_dir else 0.88),
                        ("stride_2", 9, w2, w4, w6, w8, 0.96 if is_dir else 0.88),
                        ("xor_fold", 10, w2 ^ w6, w3 ^ w7, w4 ^ w8, w5 ^ w9, 0.96 if is_dir else 0.88),
                        ("stride_3", 13, w3, w6, w9, w12, 0.96 if is_dir else 0.88),
                    )
                    for op_name, raw_span, c2, c3, c4, c5, r_score in ops:
                        if ((e_xor ^ c2 ^ c3 ^ c4) & 0xF) != c5:
                            continue
                        checksum_passed += 1
                        obj_code = (c3 << 4) | c4
                        if entity_code is not None and obj_code == entity_code:
                            continue
                        key = (c2, obj_code)
                        prev = best_raw.get(key)
                        if prev is None:
                            w_list = [WitnessCoord(position=pos, channel=ch_spec.name, operator=op_name, raw_pi_hex=combined[idx : idx + raw_span])]
                            best_raw[key] = [
                                r_score,
                                pos,
                                raw_span,
                                ch_spec.name,
                                op_name,
                                c2,
                                c3,
                                c4,
                                c5,
                                combined[idx : idx + raw_span],
                                1,
                                w_list,
                            ]
                        else:
                            prev[10] += 1
                            w_list = prev[11]
                            if len(w_list) < 3 and all(w.position != pos for w in w_list):
                                w_list.append(
                                    WitnessCoord(
                                        position=pos,
                                        channel=ch_spec.name,
                                        operator=op_name,
                                        raw_pi_hex=combined[idx : idx + raw_span],
                                    )
                                )
                            if r_score > prev[0]:
                                prev[0] = r_score
                                prev[1] = pos
                                prev[2] = raw_span
                                prev[3] = ch_spec.name
                                prev[4] = op_name
                                prev[5] = c2
                                prev[6] = c3
                                prev[7] = c4
                                prev[8] = c5
                                prev[9] = combined[idx : idx + raw_span]

            global_pos += limit
            tail_chars = combined[limit:]

        # Compute Poisson expectation lambda = total_trials / 65536 for z-score resonance
        lam = max(1e-9, total_trials / 65536.0)
        std = math.sqrt(lam)

        # Materialize SubstrateCandidate objects only for unique winning (rel, obj) pairs
        candidates: List[SubstrateCandidate] = []
        for (rel_id, obj_code), (r_score, pos, raw_span, ch_name, op_name, c2, c3, c4, c5, raw_pi_hex, occ_cnt, w_list) in best_raw.items():
            obj_entry = CONCEPT_BY_CODE[obj_code]
            z = (occ_cnt - lam) / std
            candidates.append(
                SubstrateCandidate(
                    subject=query.entity,
                    relation=ID_TO_REL[rel_id],
                    obj=obj_entry.canonical_id,
                    obj_label=obj_entry.label,
                    obj_type=obj_entry.coarse_type,
                    position=pos,
                    span_length=raw_span,
                    raw_pi_hex=raw_pi_hex,
                    derived_hex=f"{e0:x}{e1:x}{c2:x}{c3:x}{c4:x}{c5:x}",
                    channel=ch_name,
                    operator=op_name,
                    bbp_verified=False,
                    provenance_mode="blind_pi_triple",
                    retrieval_integrity=r_score,
                    decoding_integrity=1.0,
                    occurrence_count=occ_cnt,
                    z_score=round(z, 2),
                    witnesses=w_list,
                )
            )
        best_by_rel_obj = best_raw  # alias for downstream count consistency

        # Independently verify top candidates & entity coordinate via O(1)-memory BBP/Bellard
        if verify_with_bbp:
            # Verify raw pi slices of the earliest/highest-integrity discovered candidates (cap check count for speed)
            for cand in candidates[:40]:
                cand.bbp_verified = verify_pi_slice(cand.position, cand.raw_pi_hex, algo="bellard")
                if not cand.bbp_verified:
                    cand.retrieval_integrity = 0.0
            for td in text_hits.values():
                td.bbp_verified = verify_pi_slice(td.position, td.raw_hex, algo="bellard")

        digits_scanned = sum(raw_counts)
        stats = SubstrateStats(
            digits_scanned=digits_scanned,
            channels_evaluated=len(channels),
            effective_trials=total_trials,
            anchor_hits=anchor_hits,
            checksum_passed=checksum_passed,
            unique_triples_discovered=len(candidates),
            shannon_entropy_bits=_shannon_entropy(raw_counts, digits_scanned),
            transformed_entropy_bits=_shannon_entropy(trans_counts, sum(trans_counts)),
            chi_square_uniformity=_chi_square_16(raw_counts, digits_scanned),
        )
        return (
            candidates,
            list(text_hits.values()),
            list(api_hits.values()),
            raw_pi_fragments,
            entity_first_pos,
            stats,
        )


def locate_compressed_chunks_in_pi(
    hex_payload: str,
    chunk_hex_len: int = 4,
    max_digits: int = 200_000,
    backend: str = "chudnovsky",
    verify_with_bbp: bool = True,
) -> Optional[List[Tuple[str, int]]]:
    """
    Compositional pi-addressing:
    Splits E(X) = HEX(COMPRESS(X)) into chunks of `chunk_hex_len` digits (and if any
    chunk does not occur within `max_digits`, adaptively splits that chunk into 2-hex
    sub-chunks) and finds each chunk's genuine first occurrence P(c_i) in pi_16 in a
    SINGLE streaming pass using Incremental Aho-Corasick in O(L) memory.
    """
    if not hex_payload:
        return []
    chunks = [hex_payload[i : i + chunk_hex_len] for i in range(0, len(hex_payload), chunk_hex_len)]
    sub_chunks: List[str] = []
    for c in chunks:
        if len(c) == 4:
            sub_chunks.append(c[:2])
            sub_chunks.append(c[2:])
    all_patterns = list(dict.fromkeys(chunks + sub_chunks))
    ac = StreamingAhoCorasick(all_patterns, stop_when_all_found=True)

    for stream_chunk in stream_hex(max_digits=max_digits, backend=backend, chunk_size=8192):
        ac.feed(stream_chunk)
        if all(c in ac.first_positions for c in chunks):
            break

    resolved: List[Tuple[str, int]] = []
    for c in chunks:
        if c in ac.first_positions:
            resolved.append((c, ac.first_positions[c]))
        elif len(c) == 4 and c[:2] in ac.first_positions and c[2:] in ac.first_positions:
            resolved.append((c[:2], ac.first_positions[c[:2]]))
            resolved.append((c[2:], ac.first_positions[c[2:]]))
        else:
            return None

    if verify_with_bbp:
        # Cache verification per unique (chunk_hex, pos)
        checked: Dict[Tuple[str, int], bool] = {}
        for c, pos in resolved:
            k = (c, pos)
            if k not in checked:
                checked[k] = verify_pi_slice(pos, c, algo="bellard")
            if not checked[k]:
                return None
    return resolved
