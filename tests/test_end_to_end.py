"""End-to-end integration tests for PiSearchEngine."""

from pi_search.display import format_query_result
from pi_search.engine import PiSearchEngine


def test_washington_dc_end_to_end():
    eng = PiSearchEngine(backend="chudnovsky", max_digits=180_000, num_channels=48)
    res = eng.query("Where is Washington DC?")

    assert res.question == "Where is Washington DC?"
    assert res.structured_query.as_tuple_str() == "Q=(LOCATION, WashingtonDC, USA, Description)"
    assert res.success is True
    assert res.confidence is not None
    assert res.confidence.score >= 85.0
    assert res.roundtrip_verified is True
    assert res.primary_pi_position is not None and res.primary_pi_position >= 1
    assert len(res.compositional_chunks) > 0
    assert len(res.raw_pi_fragments) > 0
    assert len(res.raw_pi_writing) > 0
    assert all(cv.candidate.bbp_verified for cv in res.supported_candidates)

    ans_low = res.decoded_answer.lower()
    assert "united states" in ans_low
    assert "east coast" in ans_low or "maryland" in ans_low or "virginia" in ans_low
    assert len(res.contradicted_sample) > 0  # confirms pi noise was generated & rejected


def test_other_verified_queries():
    eng = PiSearchEngine(backend="chudnovsky", max_digits=160_000, num_channels=48)

    r_cap = eng.query("What is the capital of France?")
    assert r_cap.success is True
    assert "Paris" in r_cap.decoded_answer
    assert r_cap.confidence is not None and r_cap.confidence.score >= 85.0

    r_water = eng.query("What is the boiling point of water?")
    assert r_water.success is True
    assert "100" in r_water.decoded_answer

    r_delhi = eng.query("Where is delhi")
    assert r_delhi.success is True
    assert "India" in r_delhi.decoded_answer
    assert r_delhi.confidence is not None and r_delhi.confidence.score >= 85.0

    # Verify box formatter works cleanly in both plain and ANSI color modes
    plain_card = format_query_result(r_delhi, verbose=True, color_mode="never")
    assert "╭─" in plain_card and "╰─" in plain_card
    assert "\x1b[" not in plain_card
    color_card = format_query_result(r_delhi, verbose=True, color_mode="always")
    assert "\x1b[" in color_card


def test_unverifiable_query_explicitly_reports_failure():
    eng = PiSearchEngine(backend="chudnovsky", max_digits=120_000, num_channels=32)
    res = eng.query("Where is Atlantis?")

    assert res.success is False
    assert "UNVERIFIED" in res.decoded_answer or "FAILURE" in res.decoded_answer
    assert res.confidence is not None
    assert not res.confidence.passed
    assert res.confidence.V == 0.0
    assert res.confidence.score < 50.0
    # Offline pure-pi hypothesis should still synthesize a readable candidate with witnesses
    assert len(res.pi_hypothesis_candidates) >= 1
    assert len(res.pi_hypothesis_candidates[0].candidate.witnesses) >= 1

    # Unknown out-of-KB English phrase in offline mode must also fail verification cleanly
    res_hello_off = eng.query("What does hello mean?")
    assert res_hello_off.success is False
    assert res_hello_off.structured_query.entity == "Hello"
    assert res_hello_off.confidence is not None and not res_hello_off.confidence.passed


def test_strict_o1_bbp_backend_end_to_end():
    # Exercises strict O(1) generator memory via Bellard/BBP on a smaller prefix
    eng = PiSearchEngine(backend="bellard", max_digits=12_000, num_channels=64)
    res = eng.query("What is the capital of France?")
    # Even over 12,000 digits x 64 channels, ensure clean execution and valid status reporting
    assert res.substrate_stats.digits_scanned == 12_000
    assert res.elapsed_ms > 0
    assert res.confidence is not None
