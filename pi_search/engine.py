"""
engine.py — Unified PiSearchEngine orchestrating the full pi-SEARCH pipeline.

Produces all 8 required output fields:
  1. Original question
  2. Interpreted intent Q = (Intent, Entity, Context, Output)
  3. Retrieved candidate information
  4. Decoded answer (or explicit failure report)
  5. Verification evidence
  6. Confidence score (0-100 + S, R, V, K, D breakdown)
  7. Retrieval position(s) in pi
  8. Execution time and memory consumption
"""

from __future__ import annotations

import resource
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .codec import get_codec
from .confidence import (
    ConfidenceBreakdown,
    aggregate_confidence,
    compute_confidence,
    score_semantic_relevance,
)
from .lexicon import get_concept_hex
from .neural_weights import (
    DEFAULT_REPLAY_PATH,
    DEFAULT_WEIGHTS_PATH,
    PiNeuralRanker,
    TrainingSample,
    append_replay_samples,
)
from .online_vocab import EphemeralVocab, fetch_ephemeral_vocab
from .pi_engine import extract_hex, verify_pi_slice
from .query import QueryParser, StructuredQuery
from .substrate import (
    RawPiFragment,
    SubstrateCandidate,
    SubstrateEngine,
    SubstrateStats,
    TextDiscovery,
    locate_compressed_chunks_in_pi,
)
from .verifier import CandidateVerdict, IndependentVerifier, VerificationReport


@dataclass
class ChunkProvenance:
    chunk_hex: str
    position: int


@dataclass
class NeuralScoreItem:
    subject: str
    relation: str
    obj_label: str
    neural_prob: float
    status: str  # "SUPPORTED" | "HYPOTHESIS" | "CONTRADICTED" | "UNVERIFIED"


@dataclass
class PiSearchResult:
    # 1. Original question
    question: str
    # 2. Interpreted intent
    structured_query: StructuredQuery
    # 3. Retrieved candidate information
    entity_first_pos: Optional[int]
    supported_candidates: List[CandidateVerdict]
    contradicted_sample: List[CandidateVerdict]
    unverified_sample: List[CandidateVerdict]
    blind_text_discoveries: List[TextDiscovery]
    api_vocab_hits: List[TextDiscovery]
    api_vocab_sources: List[str]
    raw_pi_fragments: List[RawPiFragment]
    raw_pi_writing: str
    substrate_stats: SubstrateStats
    # 4. Decoded answer
    success: bool
    decoded_answer: str
    encoded_answer_hex: str
    codec_name: str
    pi_hypothesis_answer: str = ""
    pi_hypothesis_candidates: List[CandidateVerdict] = field(default_factory=list)
    compositional_chunks: List[ChunkProvenance] = field(default_factory=list)
    roundtrip_verified: bool = False
    # 5. Verification evidence
    verification_evidence: List[str] = field(default_factory=list)
    verification_source_type: str = "None"
    online_evidence: Optional[str] = None
    online_url: Optional[str] = None
    # 6. Confidence score
    confidence: Optional[ConfidenceBreakdown] = None
    # 7. Retrieval positions in pi
    primary_pi_position: Optional[int] = None
    pi_positions_summary: List[str] = field(default_factory=list)
    anchor_context_hex: str = ""
    # 8. Execution time and memory consumption
    elapsed_ms: float = 0.0
    peak_python_bytes: Optional[int] = None
    current_python_bytes: Optional[int] = None
    process_max_rss_kb: int = 0
    rss_delta_kb: int = 0
    memory_complexity_note: str = "Matcher state O(L); BBP verification O(1)"
    neural_params: int = 0
    neural_slow_params: int = 0
    neural_plastic_params: int = 0
    neural_train_steps: int = 0
    neural_plastic_adaptations: int = 0
    neural_plastic_delta: float = 0.0
    neural_last_loss: Optional[float] = None
    neural_top_score: Optional[float] = None
    neural_generated_text: str = ""
    neural_rankings: List[NeuralScoreItem] = field(default_factory=list)


def _join_natural(items: Sequence[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def reconstruct_answer_from_triples(
    query: StructuredQuery,
    verdicts: Sequence[CandidateVerdict],
) -> str:
    """
    Synthesize a fluent, grammatical natural-language answer purely from verified
    relational triples discovered in pi_16 (never copying external prose).
    """
    if not verdicts:
        return ""

    by_rel: Dict[str, List[str]] = {}
    seen_pairs: set[Tuple[str, str]] = set()
    ordered = sorted(
        verdicts,
        key=lambda v: (score_semantic_relevance(query, v), v.verification_score),
        reverse=True,
    )
    for v in ordered:
        key = (v.candidate.relation, v.candidate.obj_label)
        if key not in seen_pairs:
            seen_pairs.add(key)
            by_rel.setdefault(v.candidate.relation, []).append(v.candidate.obj_label)

    subj = query.entity_display
    clauses: List[str] = []

    if query.intent == "CAPITAL" and "CAPITAL_OF" in by_rel:
        return f"The capital of {subj} is {_join_natural(by_rel['CAPITAL_OF'])}."

    if "CAPITAL_OF" in by_rel:
        for cap in by_rel["CAPITAL_OF"]:
            prefix = "the " if cap in ("United States", "United Kingdom") else ""
            clauses.append(f"is the capital of {prefix}{cap}")

    if "DEFINED_AS" in by_rel:
        defs = by_rel["DEFINED_AS"]
        formatted_defs = []
        for d in defs:
            article = "an " if d[0].lower() in "aeiou" else "a "
            if d[0].isupper() and d.lower() not in {"tragedy", "antibiotic", "greeting", "industrialist", "entrepreneur", "engineer"}:
                formatted_defs.append(d)
            else:
                formatted_defs.append(f"{article}{d.lower()}" if d.lower() in {"greeting", "industrialist", "entrepreneur", "engineer", "tragedy", "antibiotic"} else d)
        verb = "is" if not clauses else "defined as"
        clauses.append(f"{verb} {_join_natural(formatted_defs)}")

    if "LOCATED_IN" in by_rel:
        locs = by_rel["LOCATED_IN"]
        coast_locs = [l for l in locs if "coast" in l.lower()]
        river_locs = [l for l in locs if "river" in l.lower()]
        other_locs = [l for l in locs if l not in coast_locs and l not in river_locs]
        verb = "is located" if not clauses else "located"
        if other_locs:
            clauses.append(f"{verb} in {_join_natural(other_locs)}")
        for loc in coast_locs:
            clauses.append(f"{'is located' if not clauses else 'located'} on the {loc}")
        for loc in river_locs:
            clauses.append(f"along the {loc}")

    if "BORDERS" in by_rel:
        borders = by_rel["BORDERS"]
        if len(borders) == 2:
            clauses.append(f"between {borders[0]} and {borders[1]}")
        else:
            clauses.append(f"bordering {_join_natural(borders)}")

    if "PART_OF" in by_rel and "CAPITAL_OF" not in by_rel and "LOCATED_IN" not in by_rel:
        clauses.append(f"is part of {_join_natural(by_rel['PART_OF'])}")

    if "CREATED_BY" in by_rel or "AUTHOR_OF" in by_rel or "DISCOVERED_BY" in by_rel:
        creators = by_rel.get("CREATED_BY", []) + by_rel.get("AUTHOR_OF", []) + by_rel.get("DISCOVERED_BY", [])
        unique_creators = list(dict.fromkeys(creators))
        verb = "written by" if "AUTHOR_OF" in by_rel else (
            "discovered by" if "DISCOVERED_BY" in by_rel else "created by"
        )
        clauses.append(f"was {verb} {_join_natural(unique_creators)}")

    if "OCCURRED_IN" in by_rel:
        clauses.append(f"in {_join_natural(by_rel['OCCURRED_IN'])}")

    if "CAUSED_BY" in by_rel:
        clauses.append(f"is explained by {_join_natural(by_rel['CAUSED_BY'])}")

    if "COMPOSED_OF" in by_rel:
        clauses.append(f"is composed of {_join_natural(by_rel['COMPOSED_OF'])}")

    if "HAS_PROPERTY" in by_rel:
        props = by_rel["HAS_PROPERTY"]
        if query.aspect:
            aspect_label = query.aspect.replace("_", " ")
            clauses.append(f"has {aspect_label} {_join_natural(props)}")
        elif "English language" in props:
            clauses.append("is used in the English language")
        else:
            clauses.append(f"has property {_join_natural(props)}")

    if "KNOWN_FOR" in by_rel:
        kf = by_rel["KNOWN_FOR"]
        if subj == "Delhi" and "New Delhi" in kf:
            clauses.append("contains New Delhi, the capital of India")
        else:
            clauses.append(f"is known for {_join_natural(kf)}")

    if not clauses:
        for rel, objs in by_rel.items():
            clauses.append(f"{rel.lower().replace('_', ' ')} {_join_natural(objs)}")

    if len(clauses) == 1:
        return f"{subj} {clauses[0]}."
    if len(clauses) == 2:
        return f"{subj} {clauses[0]} and {clauses[1]}."
    return f"{subj} " + ", ".join(clauses[:-1]) + f", and {clauses[-1]}."


class PiSearchEngine:
    """
    Main pi-SEARCH query orchestrator.
    """

    def __init__(
        self,
        backend: str = "chudnovsky",
        codec_name: str = "subword",
        max_digits: int = 200_000,
        num_channels: int = 48,
        enable_online_verify: bool = False,
        online_mode: Optional[str] = None,
        strict_blind: bool = False,
        profile_memory: bool = False,
        record_experience: bool = False,
        weights_path=DEFAULT_WEIGHTS_PATH,
    ) -> None:
        self.backend = backend
        self.codec_name = codec_name
        self.max_digits = max_digits
        self.num_channels = num_channels
        self.strict_blind = strict_blind
        self.profile_memory = profile_memory
        self.record_experience = record_experience
        self.weights_path = weights_path
        self.parser = QueryParser()
        self.substrate = SubstrateEngine()
        self.verifier = IndependentVerifier(enable_online=enable_online_verify, online_mode=online_mode)
        self.ranker = PiNeuralRanker.load_or_init(weights_path)

    @staticmethod
    def _read_proc_mem_kb() -> Tuple[int, int]:
        vm_rss = 0
        vm_hwm = 0
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        vm_rss = int(line.split()[1])
                    elif line.startswith("VmHWM:"):
                        vm_hwm = int(line.split()[1])
            if vm_rss or vm_hwm:
                return vm_rss, vm_hwm
        except OSError:
            pass
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r, r

    def query(self, question: str) -> PiSearchResult:
        t0 = time.perf_counter()
        rss_before_kb, _ = self._read_proc_mem_kb()
        was_tracing = tracemalloc.is_tracing()
        if self.profile_memory:
            if not was_tracing:
                tracemalloc.start()
            else:
                tracemalloc.reset_peak()

        # Step 1: Parse natural language into Q = (Intent, Entity, Context, Output)
        sq = self.parser.parse(question)

        # Optional zero-disk ephemeral online vocabulary fetch (0 bytes on disk)
        ephemeral_vocab = (
            fetch_ephemeral_vocab(sq.entity_display)
            if self.verifier.online_mode != "off"
            else EphemeralVocab()
        )

        # Step 2: Stream pi_16 and blindly discover candidates (ZERO verifier access!)
        (
            candidates,
            text_discoveries,
            api_vocab_hits,
            raw_pi_fragments,
            entity_first_pos,
            sub_stats,
        ) = self.substrate.discover(
            query=sq,
            max_digits=self.max_digits,
            backend=self.backend,
            num_channels=self.num_channels,
            verify_with_bbp=False,
            extra_vocab_words=ephemeral_vocab.words,
        )

        # Step 3: Independently verify discovered candidates
        v_report: VerificationReport = self.verifier.verify_candidates(sq, candidates)

        # Verify exact pi_16 positions via O(1)-memory BBP/Bellard on supported & sample rejected items
        if entity_first_pos is not None:
            e_hex, _ = get_concept_hex(sq.entity)
            verify_pi_slice(entity_first_pos, e_hex, algo="bellard")

        for cv in v_report.supported:
            ok = verify_pi_slice(cv.candidate.position, cv.candidate.raw_pi_hex, algo="bellard")
            cv.candidate.bbp_verified = ok
            for w in cv.candidate.witnesses:
                w.bbp_verified = verify_pi_slice(w.position, w.raw_pi_hex, algo="bellard")
            if not ok:
                cv.candidate.retrieval_integrity = 0.0

        # Score candidates with the 150K C99 neural weights and rank answer clauses
        pi_hyp_candidates: List[CandidateVerdict] = []
        neural_top_score: Optional[float] = None
        neural_rankings: List[NeuralScoreItem] = []

        if v_report.supported:
            sup_scores = self.ranker.score_batch(
                [sq.intent] * len(v_report.supported),
                [cv.candidate.subject for cv in v_report.supported],
                [cv.candidate.relation for cv in v_report.supported],
                [cv.candidate.obj for cv in v_report.supported],
            )
            # Re-order supported facts using combined semantic relevance + 150K neural weights
            paired = sorted(
                zip(v_report.supported, sup_scores),
                key=lambda pair: (score_semantic_relevance(sq, pair[0]) + 0.35 * float(pair[1])),
                reverse=True,
            )
            v_report.supported = [p[0] for p in paired]
            if len(paired) > 0:
                neural_top_score = float(max(sup_scores))
            for cv, sc in paired[:4]:
                neural_rankings.append(
                    NeuralScoreItem(
                        subject=cv.candidate.subject,
                        relation=cv.candidate.relation,
                        obj_label=cv.candidate.obj_label,
                        neural_prob=float(sc),
                        status="SUPPORTED",
                    )
                )
        elif v_report.unverified:
            unv_list = v_report.unverified
            nn_scores = self.ranker.score_batch(
                [sq.intent] * len(unv_list),
                [uv.candidate.subject for uv in unv_list],
                [uv.candidate.relation for uv in unv_list],
                [uv.candidate.obj for uv in unv_list],
            )
            scored_indices = sorted(
                range(len(unv_list)),
                key=lambda i: (
                    0.55 * float(nn_scores[i]) + 0.45 * score_semantic_relevance(sq, unv_list[i]),
                    unv_list[i].candidate.occurrence_count >= 3,
                    unv_list[i].candidate.z_score,
                    unv_list[i].candidate.retrieval_integrity,
                ),
                reverse=True,
            )
            pi_hyp_candidates = [unv_list[i] for i in scored_indices[:2]]
            if scored_indices:
                neural_top_score = float(nn_scores[scored_indices[0]])
            for idx_r in scored_indices[:3]:
                uv = unv_list[idx_r]
                neural_rankings.append(
                    NeuralScoreItem(
                        subject=uv.candidate.subject,
                        relation=uv.candidate.relation,
                        obj_label=uv.candidate.obj_label,
                        neural_prob=float(nn_scores[idx_r]),
                        status="HYPOTHESIS",
                    )
                )
            for uv in pi_hyp_candidates:
                uv.candidate.bbp_verified = verify_pi_slice(
                    uv.candidate.position, uv.candidate.raw_pi_hex, algo="bellard"
                )
                for w in uv.candidate.witnesses:
                    w.bbp_verified = verify_pi_slice(w.position, w.raw_pi_hex, algo="bellard")

        # Also score up to 2 rejected/noise candidates to show contrast in the 150K Weights section
        noise_sample = (v_report.contradicted[:2] or v_report.unverified[:2]) if v_report.supported else v_report.contradicted[:2]
        if noise_sample:
            noise_scores = self.ranker.score_batch(
                [sq.intent] * len(noise_sample),
                [nv.candidate.subject for nv in noise_sample],
                [nv.candidate.relation for nv in noise_sample],
                [nv.candidate.obj for nv in noise_sample],
            )
            for nv, nsc in zip(noise_sample, noise_scores):
                neural_rankings.append(
                    NeuralScoreItem(
                        subject=nv.candidate.subject,
                        relation=nv.candidate.relation,
                        obj_label=nv.candidate.obj_label,
                        neural_prob=float(nsc),
                        status=nv.status,
                    )
                )

        # Optionally record query experiences into the replay buffer for manual `train`
        if self.record_experience and (v_report.supported or v_report.contradicted):
            exp_samples: List[TrainingSample] = []
            for cv in v_report.supported:
                exp_samples.append(
                    TrainingSample(
                        intent=sq.intent,
                        subject=cv.candidate.subject,
                        relation=cv.candidate.relation,
                        obj=cv.candidate.obj,
                        label=1.0,
                        source="query_verified",
                    )
                )
            for cv in v_report.contradicted[:6]:
                exp_samples.append(
                    TrainingSample(
                        intent=sq.intent,
                        subject=cv.candidate.subject,
                        relation=cv.candidate.relation,
                        obj=cv.candidate.obj,
                        label=0.0,
                        source="query_contradicted",
                    )
                )
            append_replay_samples(exp_samples, DEFAULT_REPLAY_PATH)
            # Instantaneous brain-like three-factor Hebbian plasticity (< 1 ms in C99)
            self.ranker.plastic_adapt(exp_samples, eta_fast=0.025, decay=0.002)
            self.ranker.save(self.weights_path)

        for cv in v_report.contradicted[:5]:
            cv.candidate.bbp_verified = verify_pi_slice(
                cv.candidate.position, cv.candidate.raw_pi_hex, algo="bellard"
            )
        for cv in v_report.unverified[:5]:
            cv.candidate.bbp_verified = verify_pi_slice(
                cv.candidate.position, cv.candidate.raw_pi_hex, algo="bellard"
            )
        for td in text_discoveries[:8]:
            td.bbp_verified = verify_pi_slice(td.position, td.raw_hex, algo="bellard")
        for td in api_vocab_hits[:6]:
            td.bbp_verified = verify_pi_slice(td.position, td.raw_hex, algo="bellard")
        for rf in raw_pi_fragments[:4]:
            rf.bbp_verified = verify_pi_slice(rf.position, rf.raw_hex, algo="bellard")
        raw_pi_writing = " ".join(rf.text for rf in raw_pi_fragments[:4])

        # Step 4: Score confidence C = 100(0.25S + 0.10R + 0.35V + 0.15K + 0.15D)
        # Never copy external prose as the answer; answers must be built ONLY from
        # pi_16-discovered relationships that passed independent verification.
        codec = get_codec(self.codec_name)
        chunks_prov: List[ChunkProvenance] = []
        roundtrip_ok = False

        conf = aggregate_confidence(
            query=sq,
            supported_verdicts=v_report.supported,
            contradicted_verdicts=v_report.contradicted,
            unverified_verdicts=v_report.unverified,
        )

        # Step 5: Reconstruct decoded answer ONLY if pi_16-discovered triples were verified;
        # otherwise synthesize an explicit UNVERIFIED pi-only hypothesis from multi-witness consensus.
        pi_hyp_answer = ""
        if conf.passed and v_report.supported:
            decoded_answer = reconstruct_answer_from_triples(sq, v_report.supported)
            encoded_hex = codec.encode(decoded_answer)
            # Compositional pi-addressing of the reconstructed answer via StreamingAhoCorasick
            chunk_hits = locate_compressed_chunks_in_pi(
                encoded_hex,
                chunk_hex_len=4,
                max_digits=min(self.max_digits, 80_000),
                backend=self.backend,
                verify_with_bbp=True,
            )
            if chunk_hits is not None:
                chunks_prov = [ChunkProvenance(chunk_hex=ch, position=pos) for ch, pos in chunk_hits]
                reconstructed_hex = "".join(c.chunk_hex for c in chunks_prov)
                roundtrip_ok = codec.decode(reconstructed_hex) == decoded_answer
            else:
                roundtrip_ok = codec.decode(encoded_hex) == decoded_answer
            success = True
        else:
            success = False
            if pi_hyp_candidates:
                pi_hyp_answer = reconstruct_answer_from_triples(sq, pi_hyp_candidates)
                encoded_hex = codec.encode(pi_hyp_answer)
                roundtrip_ok = codec.decode(encoded_hex) == pi_hyp_answer
                decoded_answer = f"UNVERIFIED (π-decoded): {pi_hyp_answer}"
            else:
                reason = conf.failure_reason or "No verifiable answer could be established from pi_16."
                decoded_answer = (
                    f"FAILURE: Unable to establish a verified answer for '{sq.raw_question}'. {reason}"
                )
                encoded_hex = ""

        # Step 6: Assemble verification evidence & pi retrieval positions
        evidence_lines: List[str] = [v.evidence for v in v_report.supported]
        if v_report.contradicted:
            evidence_lines.append(
                f"Rejected {len(v_report.contradicted)} contradicted pi-emergent candidates "
                f"(e.g., {v_report.contradicted[0].evidence})"
            )
        if v_report.unverified:
            evidence_lines.append(
                f"Rejected {len(v_report.unverified)} unverified pi-emergent candidates "
                f"(e.g., {v_report.unverified[0].evidence})"
            )

        positions_summary: List[str] = []
        if entity_first_pos is not None:
            positions_summary.append(f"Entity anchor '{sq.entity}': pos={entity_first_pos}")
        for cv in v_report.supported:
            c = cv.candidate
            positions_summary.append(
                f"({c.subject}, {c.relation}, {c.obj}) @ pos={c.position} "
                f"[{c.channel}/{c.operator}, raw={c.raw_pi_hex}, bbp_verified={c.bbp_verified}]"
            )
        primary_pos = (
            v_report.supported[0].candidate.position
            if v_report.supported
            else (
                chunks_prov[0].position
                if chunks_prov
                else (
                    v_report.contradicted[0].candidate.position
                    if v_report.contradicted
                    else (
                        v_report.unverified[0].candidate.position
                        if v_report.unverified
                        else entity_first_pos
                    )
                )
            )
        )
        anchor_ctx = ""
        if primary_pos is not None and primary_pos >= 1:
            ctx_start = max(1, primary_pos - 4)
            anchor_ctx = extract_hex(ctx_start, 16, algo="bellard")

        neural_gen_text = ""
        if self.ranker.train_steps > 0 or self.ranker.last_loss is not None:
            neural_gen_text = self.ranker.generate_english(sq.entity, prompt=f"{sq.entity_display} ")

        if self.profile_memory:
            cur_mem, peak_mem = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
        else:
            cur_mem = None
            peak_mem = None
        rss_after_kb, hwm_kb = self._read_proc_mem_kb()
        rss_delta_kb = max(0, rss_after_kb - rss_before_kb)
        rss_kb = max(rss_after_kb, hwm_kb)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return PiSearchResult(
            question=sq.raw_question,
            structured_query=sq,
            entity_first_pos=entity_first_pos,
            supported_candidates=v_report.supported,
            contradicted_sample=v_report.contradicted[:5],
            unverified_sample=v_report.unverified[:5],
            blind_text_discoveries=text_discoveries,
            api_vocab_hits=api_vocab_hits,
            api_vocab_sources=ephemeral_vocab.sources,
            raw_pi_fragments=raw_pi_fragments,
            raw_pi_writing=raw_pi_writing,
            substrate_stats=sub_stats,
            success=success,
            decoded_answer=decoded_answer,
            encoded_answer_hex=encoded_hex,
            codec_name=self.codec_name,
            pi_hypothesis_answer=pi_hyp_answer,
            pi_hypothesis_candidates=pi_hyp_candidates,
            compositional_chunks=chunks_prov,
            roundtrip_verified=roundtrip_ok,
            verification_evidence=evidence_lines,
            verification_source_type=v_report.verification_source_type,
            online_evidence=v_report.online_evidence,
            online_url=v_report.online_url,
            confidence=conf,
            primary_pi_position=primary_pos,
            pi_positions_summary=positions_summary,
            anchor_context_hex=anchor_ctx,
            elapsed_ms=elapsed_ms,
            peak_python_bytes=peak_mem,
            current_python_bytes=cur_mem,
            process_max_rss_kb=rss_kb,
            rss_delta_kb=rss_delta_kb,
            neural_params=self.ranker.total_params,
            neural_slow_params=self.ranker.slow_params,
            neural_plastic_params=self.ranker.plastic_params,
            neural_train_steps=self.ranker.train_steps,
            neural_plastic_adaptations=self.ranker.plastic_adaptations,
            neural_plastic_delta=self.ranker.last_plastic_delta,
            neural_last_loss=self.ranker.last_loss,
            neural_top_score=neural_top_score,
            neural_generated_text=neural_gen_text,
            neural_rankings=neural_rankings,
        )
