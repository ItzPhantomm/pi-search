"""Tests for arbitrary-position pi_16 extraction and streaming generators."""

from pi_search.pi_engine import (
    _extract_hex_py_bbp,
    extract_hex,
    has_native_accel,
    stream_hex,
    verify_pi_slice,
)


PI_HEX_64 = "243f6a8885a308d313198a2e03707344a4093822299f31d0082efa98ec4e6c89"


def test_known_first_64_hex_digits_across_backends():
    for backend in ("bbp", "bellard", "chudnovsky", "spigot"):
        got = "".join(stream_hex(64, backend=backend, chunk_size=17))
        assert got == PI_HEX_64, f"Mismatch for backend={backend}: {got}"


def test_all_four_backends_agree_for_2000_digits():
    s_chu = "".join(stream_hex(2000, backend="chudnovsky", chunk_size=257))
    s_bbp = "".join(stream_hex(2000, backend="bbp", chunk_size=300))
    s_bel = "".join(stream_hex(2000, backend="bellard", chunk_size=512))
    s_spi = "".join(stream_hex(2000, backend="spigot", chunk_size=200))
    assert len(s_chu) == 2000
    assert s_chu == s_bbp == s_bel == s_spi


def test_arbitrary_position_bbp_and_bellard():
    # Known 1,000,001st hex digit block of pi (0-based 1,000,000): 6c65e52cb459
    pos_1m = extract_hex(1_000_001, 12, algo="bellard")
    pos_1m_bbp = extract_hex(1_000_001, 12, algo="bbp")
    assert pos_1m == "6c65e52cb459"
    assert pos_1m_bbp == pos_1m

    # Verify arbitrary slice around position 10,000 matches chudnovsky stream
    stream_10050 = "".join(stream_hex(10_050, backend="chudnovsky", chunk_size=4096))
    for p in (1, 7, 100, 1024, 9999):
        expected = stream_10050[p - 1 : p - 1 + 16]
        assert extract_hex(p, 16, algo="bbp") == expected
        assert extract_hex(p, 16, algo="bellard") == expected
        assert verify_pi_slice(p, expected, algo="bellard")


def test_pure_python_bbp_fallback_matches():
    assert has_native_accel()  # GCC should compile libpi_bbp.so in this environment
    py_slice = _extract_hex_py_bbp(1, 32)
    assert py_slice == PI_HEX_64[:32]
    assert _extract_hex_py_bbp(50, 10) == extract_hex(50, 10, algo="bellard")


def test_verify_pi_slice_rejects_mismatch():
    assert verify_pi_slice(1, "243f6a88")
    assert not verify_pi_slice(1, "243f6a89")
    assert not verify_pi_slice(0, "243f")
