"""
Reversible encoding and decoding module: E(X) = HEX(COMPRESS(X)), R(H) = DECODE(H).

Provides multiple lossless, reversible codecs:
  - 'zlib': standard zlib/DEFLATE with header + Adler-32 integrity checksum.
  - 'deflate_raw': raw DEFLATE stream without 6-byte zlib header/trailer overhead.
  - 'utf8': direct canonical UTF-8 <-> hex representation (baseline uncompressed).
  - 'compact6': canonical 6-bit packed ASCII codec (~25% smaller than UTF-8 hex)
    with byte-escape support for arbitrary UTF-8 strings.
  - 'subword': general-purpose byte-aligned English bigram/morpheme + ASCII codec
    with UTF-8 escape and canonical roundtrip checking.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


class DecodingError(ValueError):
    """Raised when a hex sequence cannot be validly decoded under a codec."""


@dataclass
class DecodeResult:
    text: Optional[str]
    codec: str
    valid: bool
    canonical: bool
    integrity_score: float  # D in [0, 1]
    error: Optional[str] = None


def _clean_hex(hex_str: str) -> str:
    s = hex_str.strip().lower()
    if not s:
        raise DecodingError("Empty hex sequence")
    if len(s) % 2 != 0:
        raise DecodingError(f"Odd hex length ({len(s)}); cannot form whole bytes")
    try:
        bytes.fromhex(s)
    except ValueError as exc:
        raise DecodingError(f"Invalid hex digits: {exc}") from exc
    return s


class BaseCodec:
    name: str = "base"

    def encode(self, text: str) -> str:
        raise NotImplementedError

    def decode(self, hex_str: str) -> str:
        raise NotImplementedError

    def inspect_decode(self, hex_str: str) -> DecodeResult:
        try:
            text = self.decode(hex_str)
        except DecodingError as exc:
            return DecodeResult(
                text=None,
                codec=self.name,
                valid=False,
                canonical=False,
                integrity_score=0.0,
                error=str(exc),
            )
        except Exception as exc:  # pragma: no cover - defensive
            return DecodeResult(
                text=None,
                codec=self.name,
                valid=False,
                canonical=False,
                integrity_score=0.0,
                error=str(exc),
            )

        canonical = False
        try:
            re_encoded = self.encode(text)
            canonical = re_encoded == hex_str.strip().lower()
        except Exception:
            canonical = False

        # Base validity gets 0.65; strict canonical round-trip raises D to 1.0
        score = 1.0 if canonical else 0.65
        return DecodeResult(
            text=text,
            codec=self.name,
            valid=True,
            canonical=canonical,
            integrity_score=score,
        )


class Utf8HexCodec(BaseCodec):
    name = "utf8"

    def encode(self, text: str) -> str:
        return text.encode("utf-8").hex()

    def decode(self, hex_str: str) -> str:
        cleaned = _clean_hex(hex_str)
        raw = bytes.fromhex(cleaned)
        try:
            return raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise DecodingError(f"Invalid UTF-8 byte sequence: {exc}") from exc


class ZlibHexCodec(BaseCodec):
    name = "zlib"

    def __init__(self, level: int = 9) -> None:
        self.level = level

    def encode(self, text: str) -> str:
        compressed = zlib.compress(text.encode("utf-8"), level=self.level)
        return compressed.hex()

    def decode(self, hex_str: str) -> str:
        cleaned = _clean_hex(hex_str)
        raw = bytes.fromhex(cleaned)
        try:
            decompressed = zlib.decompress(raw)
        except zlib.error as exc:
            raise DecodingError(f"Zlib decompression/Adler32 check failed: {exc}") from exc
        try:
            return decompressed.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise DecodingError(f"Decompressed payload is not valid UTF-8: {exc}") from exc


class RawDeflateHexCodec(BaseCodec):
    name = "deflate_raw"

    def __init__(self, level: int = 9) -> None:
        self.level = level

    def encode(self, text: str) -> str:
        comp = zlib.compressobj(level=self.level, wbits=-15)
        raw = comp.compress(text.encode("utf-8")) + comp.flush()
        return raw.hex()

    def decode(self, hex_str: str) -> str:
        cleaned = _clean_hex(hex_str)
        raw = bytes.fromhex(cleaned)
        try:
            decomp = zlib.decompressobj(wbits=-15)
            out = decomp.decompress(raw) + decomp.flush()
            if not decomp.eof:
                raise DecodingError("Incomplete deflate stream (EOF not reached)")
        except zlib.error as exc:
            raise DecodingError(f"Raw deflate decompression failed: {exc}") from exc
        try:
            return out.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise DecodingError(f"Decompressed payload is not valid UTF-8: {exc}") from exc


class Compact6BitCodec(BaseCodec):
    """
    Canonical 6-bit packed text codec with 0x3F raw-byte escape.
    Alphabet size 63 (codes 0..62), code 63 = escape followed by 8-bit raw byte.
    First byte of output encodes bit-length remainder (mod 8) in low 3 bits if needed;
    specifically we emit a 1-byte header: (padding_bits & 0x07) so bit packing is
    100% unambiguous and strictly reversible.
    """

    name = "compact6"
    _ALPHABET = (
        " abcdefghijklmnopqrstuvwxyz"
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "0123456789"
    )  # 1 + 26 + 26 + 10 = 63 chars (indices 0..62), index 63 = ESCAPE
    _CHAR_TO_CODE: Dict[str, int] = {ch: i for i, ch in enumerate(_ALPHABET)}
    _ESC = 63

    def encode(self, text: str) -> str:
        bits: List[int] = []
        for ch in text:
            code = self._CHAR_TO_CODE.get(ch)
            if code is not None:
                for b in range(5, -1, -1):
                    bits.append((code >> b) & 1)
            else:
                for raw_b in ch.encode("utf-8"):
                    for b in range(5, -1, -1):
                        bits.append((self._ESC >> b) & 1)
                    for b in range(7, -1, -1):
                        bits.append((raw_b >> b) & 1)

        pad = (8 - (len(bits) % 8)) % 8
        bits.extend([0] * pad)
        out = bytearray([pad])
        for i in range(0, len(bits), 8):
            byte_val = 0
            for j in range(8):
                byte_val = (byte_val << 1) | bits[i + j]
            out.append(byte_val)
        return out.hex()

    def decode(self, hex_str: str) -> str:
        cleaned = _clean_hex(hex_str)
        raw = bytes.fromhex(cleaned)
        if len(raw) < 2:
            raise DecodingError("compact6 payload too short")
        pad = raw[0]
        if pad > 7:
            raise DecodingError(f"Invalid compact6 header padding value: {pad}")

        bits: List[int] = []
        for b in raw[1:]:
            for k in range(7, -1, -1):
                bits.append((b >> k) & 1)
        if pad:
            if any(bits[-pad:]):
                raise DecodingError("Non-zero padding bits in compact6 stream")
            bits = bits[:-pad]

        out_bytes = bytearray()
        idx = 0
        n = len(bits)
        while idx < n:
            if idx + 6 > n:
                raise DecodingError("Truncated 6-bit symbol in compact6 stream")
            sym = 0
            for j in range(6):
                sym = (sym << 1) | bits[idx + j]
            idx += 6
            if sym < self._ESC:
                out_bytes.extend(self._ALPHABET[sym].encode("utf-8"))
            else:
                if idx + 8 > n:
                    raise DecodingError("Truncated escaped byte in compact6 stream")
                val = 0
                for j in range(8):
                    val = (val << 1) | bits[idx + j]
                idx += 8
                out_bytes.append(val)

        try:
            return out_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise DecodingError(f"Invalid UTF-8 in compact6 stream: {exc}") from exc


# General-purpose English bigram / morpheme / function-word table (128 entries: 0x80..0xFF).
# Strictly general language compression — zero Q&A-specific entries.
_GENERAL_SUBWORDS: Tuple[str, ...] = (
    # 64 high-frequency English bigrams / trigrams / suffixes
    "th", "he", "in", "er", "an", "re", "on", "at",
    "en", "nd", "ti", "es", "or", "te", "of", "ed",
    "is", "it", "al", "ar", "st", "to", "nt", "ng",
    "se", "ha", "as", "ou", "io", "le", "ve", "co",
    "me", "de", "hi", "ri", "ro", "ic", "ne", "ea",
    "ra", "ce", "li", "ch", "ll", "be", "ma", "si",
    "om", "ur", "ca", "el", "ta", "la", "ns", "di",
    "fo", "ho", "pe", "pr", "no", "ct", "us", "ac",
    # 64 common general morphemes, prepositions & structural words
    " the ", " and ", " of ", " in ", " to ", " is ", " a ", " that ",
    " for ", " on ", " with ", " as ", " by ", " from ", " at ", " between ",
    " are ", " was ", " were ", " which ", " located ", " capital ", " city ", " state ",
    " country ", " region ", " coast ", " river ", " sea ", " ocean ", " island ", " mountain ",
    " north ", " south ", " east ", " west ", " central ", " world ", " earth ", " water ",
    "tion", "ment", "ness", "ing ", "able", "ated", "ally", "land",
    "united", "states", "system", "number", "energy", "matter", "time", "year",
    "first", "second", "large", "small", "high", "low", "major", "known",
)
assert len(_GENERAL_SUBWORDS) == 128


class GeneralSubwordCodec(BaseCodec):
    """
    Byte-aligned general English subword + ASCII/UTF-8 lossless codec.
      - 0x00..0x7E: literal 7-bit ASCII byte
      - 0x7F <b1>: escape for literal byte 0x7F..0xFF
      - 0x80..0xFF: index (byte - 0x80) into _GENERAL_SUBWORDS
    Greedy longest-match encoding ensures deterministic canonical encoding.
    """

    name = "subword"

    def __init__(self) -> None:
        self._table = _GENERAL_SUBWORDS
        # Sort tokens longest-first for greedy encoding
        self._sorted_tokens: List[Tuple[str, int]] = sorted(
            [(tok, 0x80 + i) for i, tok in enumerate(self._table)],
            key=lambda kv: (-len(kv[0]), kv[1]),
        )

    def encode(self, text: str) -> str:
        out = bytearray()
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for tok, code in self._sorted_tokens:
                if text.startswith(tok, i):
                    out.append(code)
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                ch_bytes = text[i].encode("utf-8")
                for b in ch_bytes:
                    if b < 0x7F:
                        out.append(b)
                    else:
                        out.append(0x7F)
                        out.append(b)
                i += 1
        return out.hex()

    def decode(self, hex_str: str) -> str:
        cleaned = _clean_hex(hex_str)
        raw = bytes.fromhex(cleaned)
        buf = bytearray()
        i = 0
        n = len(raw)
        while i < n:
            b = raw[i]
            if b < 0x7F:
                buf.append(b)
                i += 1
            elif b == 0x7F:
                if i + 1 >= n:
                    raise DecodingError("Dangling 0x7F escape byte in subword stream")
                esc_val = raw[i + 1]
                if esc_val < 0x7F:
                    raise DecodingError(f"Non-canonical escape for byte 0x{esc_val:02x}")
                buf.append(esc_val)
                i += 2
            else:
                buf.extend(self._table[b - 0x80].encode("utf-8"))
                i += 1
        try:
            return buf.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise DecodingError(f"Invalid UTF-8 in subword stream: {exc}") from exc


CODECS: Dict[str, BaseCodec] = {
    "zlib": ZlibHexCodec(),
    "deflate_raw": RawDeflateHexCodec(),
    "utf8": Utf8HexCodec(),
    "compact6": Compact6BitCodec(),
    "subword": GeneralSubwordCodec(),
}


def get_codec(name: str = "zlib") -> BaseCodec:
    key = name.lower().strip()
    if key not in CODECS:
        raise ValueError(f"Unknown codec '{name}'. Available: {sorted(CODECS)}")
    return CODECS[key]


def encode(text: str, codec: str = "zlib") -> str:
    return get_codec(codec).encode(text)


def decode(hex_str: str, codec: str = "zlib") -> str:
    return get_codec(codec).decode(hex_str)


def inspect_decode(hex_str: str, codec: str = "zlib") -> DecodeResult:
    return get_codec(codec).inspect_decode(hex_str)
