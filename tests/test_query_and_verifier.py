"""Tests for NL query decomposition Q=(Intent, Entity, Context, Output) and isolated verification."""

from pi_search.query import QueryParser
from pi_search.substrate import SubstrateCandidate
from pi_search.verifier import IndependentVerifier


def test_washington_dc_query_decomposition():
    parser = QueryParser()
    q = parser.parse("Where is Washington DC?")
    assert q.intent == "LOCATION"
    assert q.entity == "WashingtonDC"
    assert q.context == "USA"
    assert q.output == "Description"
    assert q.as_tuple_str() == "Q=(LOCATION, WashingtonDC, USA, Description)"


def test_diverse_intent_parsing():
    parser = QueryParser()

    q_cap = parser.parse("What is the capital of France?")
    assert q_cap.intent == "CAPITAL"
    assert q_cap.entity == "France"
    assert q_cap.output == "EntityName"

    q_auth = parser.parse("Who wrote Hamlet?")
    assert q_auth.intent == "CREATOR"
    assert q_auth.entity == "Hamlet"

    q_time = parser.parse("When was Python created?")
    assert q_time.intent == "TIME"
    assert q_time.entity == "Python"

    q_prop = parser.parse("What is the boiling point of water?")
    assert q_prop.intent == "PROPERTY"
    assert q_prop.entity == "Water"
    assert q_prop.aspect == "boiling_point"
    assert q_prop.output == "NumericValue"

    q_exp = parser.parse("Why is the sky blue?")
    assert q_exp.intent == "EXPLANATION"
    assert q_exp.entity == "Sky"

    q_mean = parser.parse("What does hello mean?")
    assert q_mean.intent == "DEFINITION"
    assert q_mean.entity == "Hello"
    assert q_mean.context == "Language"


def test_verifier_supports_true_contradicts_false_and_rejects_unverified():
    parser = QueryParser()
    verifier = IndependentVerifier(enable_online=False)

    q_dc = parser.parse("Where is Washington DC?")
    c_true = SubstrateCandidate(
        subject="WashingtonDC",
        relation="CAPITAL_OF",
        obj="UnitedStates",
        obj_label="United States",
        obj_type="Country",
        position=43714,
        span_length=6,
        raw_pi_hex="e9264b",
        derived_hex="001012",
        channel="T_Q[44]",
        operator="contiguous",
        bbp_verified=True,
    )
    c_false_cap = SubstrateCandidate(
        subject="WashingtonDC",
        relation="CAPITAL_OF",
        obj="France",
        obj_label="France",
        obj_type="Country",
        position=1234,
        span_length=6,
        raw_pi_hex="001076",
        derived_hex="001076",
        channel="direct",
        operator="contiguous",
        bbp_verified=True,
    )
    c_false_mars = SubstrateCandidate(
        subject="WashingtonDC",
        relation="LOCATED_IN",
        obj="Mars",
        obj_label="Mars",
        obj_type="Planet",
        position=5678,
        span_length=6,
        raw_pi_hex="000422",
        derived_hex="000422",
        channel="direct",
        operator="contiguous",
        bbp_verified=True,
    )
    report = verifier.verify_candidates(q_dc, [c_true, c_false_cap, c_false_mars])
    assert len(report.supported) == 1
    assert report.supported[0].candidate.obj == "UnitedStates"
    assert len(report.contradicted) == 2

    # Completely unknown mythical entity must produce zero supported facts
    q_atl = parser.parse("Where is Atlantis?")
    c_atl = SubstrateCandidate(
        subject="Atlantis",
        relation="LOCATED_IN",
        obj="PacificOcean",
        obj_label="Pacific Ocean",
        obj_type="GeographicFeature",
        position=999,
        span_length=6,
        raw_pi_hex="3f02b8",
        derived_hex="3f02b8",
        channel="direct",
        operator="contiguous",
        bbp_verified=True,
    )
    rep_atl = verifier.verify_candidates(q_atl, [c_atl])
    assert len(rep_atl.supported) == 0
    assert len(rep_atl.unverified) == 1
