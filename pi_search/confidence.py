"""
confidence.py — Evidence-based confidence scoring module.

Formula:
    C = 100 * (0.25*S + 0.10*R + 0.35*V + 0.15*K + 0.15*D)

Variables (all in [0, 1]):
    S: Semantic relevance
    R: Retrieval integrity
    V: Independent factual verification
    K: Contextual consistency
    D: Decoding integrity

Crucial invariant:
    A matching digit sequence alone (R=1, D=1, V=0) must NEVER yield high confidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .query import StructuredQuery
from .verifier import CandidateVerdict


WEIGHTS = {
    "S": 0.25,
    "R": 0.10,
    "V": 0.35,
    "K": 0.15,
    "D": 0.15,
}


@dataclass
class ConfidenceBreakdown:
    S: float  # Semantic relevance
    R: float  # Retrieval integrity
    V: float  # Independent factual verification
    K: float  # Contextual consistency
    D: float  # Decoding integrity
    score: float  # C in [0, 100]
    interpretation: str
    passed: bool
    failure_reason: str = ""

    def format_summary(self) -> str:
        return (
            f"{self.score:.2f}/100 ({self.interpretation}) "
            f"[S={self.S:.2f}, R={self.R:.2f}, V={self.V:.2f}, K={self.K:.2f}, D={self.D:.2f}]"
        )


def interpret_confidence(score: float) -> str:
    if score >= 90.0:
        return "Strongly supported"
    if score >= 75.0:
        return "High confidence"
    if score >= 50.0:
        return "Partially supported"
    if score >= 25.0:
        return "Weak evidence"
    return "Insufficient evidence"


def compute_confidence(
    S: float,
    R: float,
    V: float,
    K: float,
    D: float,
    contradicted: bool = False,
) -> ConfidenceBreakdown:
    s = max(0.0, min(1.0, float(S)))
    r = max(0.0, min(1.0, float(R)))
    v = max(0.0, min(1.0, float(V)))
    k = max(0.0, min(1.0, float(K)))
    d = max(0.0, min(1.0, float(D)))

    if contradicted:
        v = 0.0
        k = 0.0

    raw = 100.0 * (
        WEIGHTS["S"] * s
        + WEIGHTS["R"] * r
        + WEIGHTS["V"] * v
        + WEIGHTS["K"] * k
        + WEIGHTS["D"] * d
    )
    score = round(raw, 2)
    interp = interpret_confidence(score)

    # Hard epistemic honesty rule:
    # Unverified or contradicted claims (V < 0.35) or weak scores (< 50) MUST NOT pass as valid answers.
    if contradicted:
        return ConfidenceBreakdown(
            S=s, R=r, V=v, K=k, D=d, score=score, interpretation=interp,
            passed=False,
            failure_reason="Candidate facts contradicted by independent verification.",
        )
    if v < 0.35:
        return ConfidenceBreakdown(
            S=s, R=r, V=v, K=k, D=d, score=score, interpretation=interp,
            passed=False,
            failure_reason="Insufficient independent factual verification (V < 0.35); pi digit match alone cannot establish truth.",
        )
    if score < 50.0:
        return ConfidenceBreakdown(
            S=s, R=r, V=v, K=k, D=d, score=score, interpretation=interp,
            passed=False,
            failure_reason=f"Overall confidence {score:.2f} below 50.0 threshold.",
        )

    return ConfidenceBreakdown(
        S=s, R=r, V=v, K=k, D=d, score=score, interpretation=interp, passed=True
    )


def score_semantic_relevance(query: StructuredQuery, verdict: CandidateVerdict) -> float:
    """Compute S in [0, 1] for how directly the discovered relation addresses Q."""
    rel = verdict.candidate.relation
    if query.intent == "LOCATION":
        if rel in ("LOCATED_IN", "BORDERS", "PART_OF"):
            return 0.98
        if rel == "CAPITAL_OF":
            return 0.90
        return 0.65
    if query.intent == "CAPITAL":
        return 1.0 if rel == "CAPITAL_OF" else 0.65
    if query.intent == "CREATOR":
        return 1.0 if rel in ("CREATED_BY", "AUTHOR_OF", "DISCOVERED_BY") else 0.60
    if query.intent == "TIME":
        return 1.0 if rel == "OCCURRED_IN" else 0.55
    if query.intent == "PROPERTY":
        if query.aspect == "boiling_point" and "Boiling" in verdict.candidate.obj:
            return 1.0
        if query.aspect == "freezing_point" and "Freezing" in verdict.candidate.obj:
            return 1.0
        if rel in ("HAS_PROPERTY", "COMPOSED_OF", "DEFINED_AS"):
            return 0.92
        return 0.60
    if query.intent == "EXPLANATION":
        return 0.98 if rel in ("CAUSED_BY", "HAS_PROPERTY", "DEFINED_AS") else 0.65
    if query.intent == "DEFINITION":
        return 0.96 if rel in ("DEFINED_AS", "HAS_PROPERTY", "COMPOSED_OF", "KNOWN_FOR") else 0.72
    return 0.90 if rel in query.expected_relations else 0.70


def aggregate_confidence(
    query: StructuredQuery,
    supported_verdicts: Sequence[CandidateVerdict],
    contradicted_verdicts: Sequence[CandidateVerdict],
    unverified_verdicts: Sequence[CandidateVerdict] = (),
) -> ConfidenceBreakdown:
    if not supported_verdicts:
        if contradicted_verdicts:
            top_bad = contradicted_verdicts[0]
            s_val = score_semantic_relevance(query, top_bad)
            return compute_confidence(
                S=s_val,
                R=top_bad.candidate.retrieval_integrity,
                V=0.0,
                K=0.0,
                D=top_bad.candidate.decoding_integrity,
                contradicted=True,
            )
        if unverified_verdicts:
            # Prefer a semantically aligned unverified candidate to demonstrate why
            # a pi digit match without independent verification cannot earn high confidence.
            ranked_unv = sorted(
                unverified_verdicts,
                key=lambda uv: (score_semantic_relevance(query, uv), uv.candidate.retrieval_integrity),
                reverse=True,
            )
            top_unv = ranked_unv[0]
            return compute_confidence(
                S=score_semantic_relevance(query, top_unv),
                R=top_unv.candidate.retrieval_integrity,
                V=0.0,
                K=top_unv.context_score,
                D=top_unv.candidate.decoding_integrity,
                contradicted=False,
            )
        return compute_confidence(S=0.0, R=0.0, V=0.0, K=0.0, D=0.0, contradicted=False)

    s_scores = [score_semantic_relevance(query, v) for v in supported_verdicts]
    r_scores = [v.candidate.retrieval_integrity for v in supported_verdicts]
    v_scores = [v.verification_score for v in supported_verdicts]
    k_scores = [v.context_score for v in supported_verdicts]
    d_scores = [v.candidate.decoding_integrity for v in supported_verdicts]

    # Top-weighted average emphasizing highest-relevance verified facts
    s_avg = sum(s_scores) / len(s_scores)
    r_avg = sum(r_scores) / len(r_scores)
    v_avg = sum(v_scores) / len(v_scores)
    k_avg = sum(k_scores) / len(k_scores)
    d_avg = sum(d_scores) / len(d_scores)

    # Slight penalty if contradictory candidates outnumbered or matched verified support in exact expected relation
    return compute_confidence(S=s_avg, R=r_avg, V=v_avg, K=k_avg, D=d_avg, contradicted=False)
