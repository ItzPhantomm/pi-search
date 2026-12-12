"""Tests for reversible codecs E(X) = HEX(COMPRESS(X)) and R(H) = DECODE(H)."""

import pytest

from pi_search.codec import CODECS, DecodingError, decode, encode, inspect_decode


SAMPLES = [
    "Washington, D.C. is the capital of the United States, located on the East Coast, between Maryland and Virginia.",
    "DC",
    "100 degrees Celsius (212 F)",
    "pi_16 = 3.243f6a88...",
    "Cafe\u00e9 & \u03c0-SEARCH!",
]


def test_all_codecs_lossless_roundtrip():
    for codec_name in CODECS:
        for text in SAMPLES:
            hx = encode(text, codec=codec_name)
            assert all(c in "0123456789abcdef" for c in hx)
            recovered = decode(hx, codec=codec_name)
            assert recovered == text, f"Roundtrip failed for codec={codec_name}: {text!r}"
            info = inspect_decode(hx, codec=codec_name)
            assert info.valid
            assert info.canonical
            assert info.integrity_score == 1.0


def test_corruption_and_invalid_hex_detection():
    for codec_name in ("zlib", "deflate_raw", "compact6"):
        hx = encode("Washington, D.C. is the capital of the United States.", codec=codec_name)
        # Flip last byte
        bad = hx[:-2] + f"{(int(hx[-2:], 16) ^ 0xFF):02x}"
        res = inspect_decode(bad, codec=codec_name)
        if codec_name == "zlib":
            assert not res.valid
            assert res.integrity_score == 0.0
        # Odd-length hex always fails
        with pytest.raises(DecodingError):
            decode(hx + "a", codec=codec_name)


def test_compression_reduces_english_size_over_utf8():
    sentence = SAMPLES[0]
    utf8_len = len(encode(sentence, codec="utf8"))
    subword_len = len(encode(sentence, codec="subword"))
    compact6_len = len(encode(sentence, codec="compact6"))
    assert subword_len < utf8_len
    assert compact6_len < utf8_len
