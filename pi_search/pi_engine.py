"""
pi_engine.py — Zero-database hexadecimal pi extraction and streaming generation.

Coordinate convention:
    pi_16 = 3.d_1 d_2 d_3 ...
    Positions are 1-based over the fractional hex digits:
        pos=1 -> '2', pos=2 -> '4', pos=3 -> '3', pos=4 -> 'f', ...

Backends:
    - 'bbp': O(1) memory Bailey-Borwein-Plouffe arbitrary-position & chunked streamer
    - 'bellard': O(1) memory Bellard base-2/hex arbitrary-position & chunked streamer
    - 'chudnovsky': Binary-splitting Chudnovsky rational streaming via incremental
      integer division (fast up to 10^6+ hex digits with zero disk database)
    - 'spigot': Unbounded Gibbons base-16 spigot algorithm (O(N^2) time, O(N) bigint state)
"""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional


_NATIVE_DIR = Path(__file__).resolve().parent / "native"
_C_SRC = _NATIVE_DIR / "pi_bbp.c"
_SO_PATH = _NATIVE_DIR / "libpi_bbp.so"


def _load_native_lib() -> Optional[ctypes.CDLL]:
    if not _SO_PATH.exists() and _C_SRC.exists():
        try:
            subprocess.run(
                [
                    "gcc",
                    "-O3",
                    "-shared",
                    "-fPIC",
                    "-pthread",
                    str(_C_SRC),
                    "-lm",
                    "-o",
                    str(_SO_PATH),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            return None

    if not _SO_PATH.exists():
        return None
    try:
        lib = ctypes.CDLL(str(_SO_PATH))
        lib.pi_extract_hex.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        lib.pi_extract_hex.restype = ctypes.c_int
        lib.pi_extract_hex_mt.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.pi_extract_hex_mt.restype = ctypes.c_int
        return lib
    except Exception:
        return None


_LIB = _load_native_lib()


def has_native_accel() -> bool:
    return _LIB is not None


def _bbp_series_py(d: int, j: int) -> float:
    s = 0.0
    for k in range(d + 1):
        m = 8 * k + j
        r = pow(16, d - k, m)
        s = (s + r / m) % 1.0
    p = 1.0 / 16.0
    k = d + 1
    while True:
        term = p / (8 * k + j)
        if term < 1e-17:
            break
        s = (s + term) % 1.0
        p /= 16.0
        k += 1
    return s


def _extract_hex_py_bbp(pos: int, length: int) -> str:
    """Pure-Python O(1)-memory BBP fallback extracting 4 hex digits per step."""
    if pos < 1:
        raise ValueError("Position must be >= 1 (1-based fractional hex index)")
    out = []
    written = 0
    while written < length:
        d = pos + written - 1
        x = (
            4.0 * _bbp_series_py(d, 1)
            - 2.0 * _bbp_series_py(d, 4)
            - _bbp_series_py(d, 5)
            - _bbp_series_py(d, 6)
        ) % 1.0
        take = min(4, length - written)
        for _ in range(take):
            x *= 16.0
            digit = int(x) & 0xF
            x -= digit
            out.append(format(digit, "x"))
        written += take
    return "".join(out)


def extract_hex(pos: int, length: int, algo: str = "bellard") -> str:
    """
    Extract `length` lowercase hex digits starting at 1-based fractional position `pos`.
    Uses O(1) memory regardless of `pos`.
    """
    if pos < 1:
        raise ValueError(f"Position must be >= 1, got {pos}")
    if length < 0:
        raise ValueError(f"Length must be >= 0, got {length}")
    if length == 0:
        return ""

    key = algo.lower().strip()
    if _LIB is not None and key in ("bbp", "bellard"):
        algo_code = 1 if key == "bellard" else 0
        buf = ctypes.create_string_buffer(length + 1)
        rc = _LIB.pi_extract_hex(ctypes.c_uint64(pos), ctypes.c_uint64(length), buf, algo_code)
        if rc == 0:
            return buf.value.decode("ascii")

    return _extract_hex_py_bbp(pos, length)


def verify_pi_slice(pos: int, expected_hex: str, algo: str = "bellard") -> bool:
    """Independently verify that pi_16[pos : pos + len(expected_hex)] == expected_hex via O(1) BBP/Bellard."""
    target = expected_hex.lower()
    if not target or pos < 1:
        return False
    actual = extract_hex(pos, len(target), algo=algo)
    return actual == target


@dataclass
class StreamMetadata:
    backend: str
    generator_space_complexity: str
    transient_state_bytes: int


def _stream_bbp_like(
    max_digits: int,
    algo: str = "bellard",
    chunk_size: int = 4096,
    start_pos: int = 1,
    threads: Optional[int] = None,
) -> Iterator[str]:
    if threads is None:
        threads = min(8, os.cpu_count() or 1)
    algo_code = 1 if algo == "bellard" else 0
    pos = start_pos
    remaining = max_digits
    buf = ctypes.create_string_buffer(chunk_size + 1) if _LIB is not None else None

    while remaining > 0:
        take = min(chunk_size, remaining)
        if _LIB is not None and buf is not None:
            rc = _LIB.pi_extract_hex_mt(
                ctypes.c_uint64(pos),
                ctypes.c_uint64(take),
                buf,
                algo_code,
                int(threads),
            )
            if rc != 0:
                raise RuntimeError("Native pi_extract_hex_mt failed")
            yield buf.raw[:take].decode("ascii")
        else:
            yield _extract_hex_py_bbp(pos, take)
        pos += take
        remaining -= take


def _chudnovsky_bs(a: int, b: int):
    if b - a == 1:
        if a == 0:
            p = q = 1
        else:
            p = (6 * a - 5) * (2 * a - 1) * (6 * a - 1)
            q = a * a * a * 10939058860032000
        t = p * (13591409 + 545140134 * a)
        if a & 1:
            t = -t
        return p, q, t
    m = (a + b) // 2
    p1, q1, t1 = _chudnovsky_bs(a, m)
    p2, q2, t2 = _chudnovsky_bs(m, b)
    return p1 * p2, q1 * q2, t1 * q2 + p1 * t2


def _stream_chudnovsky(
    max_digits: int,
    chunk_size: int = 4096,
    start_pos: int = 1,
) -> Iterator[str]:
    """
    Compute exact fractional rational representation of pi via Chudnovsky binary splitting
    for total_needed = start_pos - 1 + max_digits, then stream hex digits chunk-by-chunk
    via incremental integer long division without materializing the full hex string.
    """
    total_digits = (start_pos - 1) + max_digits
    if total_digits <= 0:
        return
    # Guard digits prevent division truncation drift at the end
    guard = 16
    target_hex = total_digits + guard
    terms = max(2, int(target_hex / 11.7) + 4)
    _, q, t = _chudnovsky_bs(0, terms)

    # pi = (426880 * sqrt(10005) * q) / t
    bits = target_hex * 4
    sqrt_scaled = math.isqrt(10005 << (2 * bits))
    num = 426880 * sqrt_scaled * q
    den = t
    # Free intermediate bigints quickly
    del q, t, sqrt_scaled

    # Fractional remainder modulo 1 (removing integer part 3 * den << bits)
    # Specifically, pi * 2^bits ≈ num / den.
    pi_int = num // den
    frac = pi_int - (3 << bits)
    del num, den, pi_int

    # Skip start_pos - 1 digits without building a string
    skip = start_pos - 1
    rem_bits = bits - skip * 4
    if skip > 0:
        frac &= (1 << rem_bits) - 1

    emitted = 0
    while emitted < max_digits:
        take = min(chunk_size, max_digits - emitted)
        shift = rem_bits - take * 4
        val = frac >> shift
        frac &= (1 << shift) - 1
        rem_bits = shift
        yield format(val, f"0{take}x")
        emitted += take


def _stream_spigot_hex(
    max_digits: int,
    chunk_size: int = 4096,
    start_pos: int = 1,
) -> Iterator[str]:
    """
    Gibbons' unbounded base-16 spigot algorithm.
    Generates fractional hex digits sequentially with unbounded bigint state (O(N) space, O(N^2) time).
    """
    q, r, t, k, n, l = 1, 0, 1, 1, 3, 3
    skipped_int = False
    pos = 1
    buf = []
    emitted = 0

    while emitted < max_digits:
        if 4 * q + r - t < n * t:
            if not skipped_int:
                # First emitted digit is integer part '3'
                skipped_int = True
            else:
                if pos >= start_pos:
                    buf.append(format(n, "x"))
                    emitted += 1
                    if len(buf) >= chunk_size:
                        yield "".join(buf)
                        buf.clear()
                pos += 1
            nr = 16 * (r - n * t)
            n = (16 * (3 * q + r)) // t - 16 * n
            q *= 16
            r = nr
        else:
            nr = (2 * q + r) * l
            nn = (q * (7 * k + 2) + r * l) // (t * l)
            q *= k
            t *= l
            l += 2
            k += 1
            n = nn
            r = nr

    if buf:
        yield "".join(buf)


def stream_hex(
    max_digits: int,
    backend: str = "chudnovsky",
    chunk_size: int = 4096,
    start_pos: int = 1,
    threads: Optional[int] = None,
) -> Iterator[str]:
    """
    Stream up to `max_digits` fractional hex digits of pi starting at 1-based `start_pos`.
    """
    if max_digits <= 0:
        return
    if start_pos < 1:
        raise ValueError(f"start_pos must be >= 1, got {start_pos}")
    key = backend.lower().strip()
    if key in ("bbp", "bellard"):
        yield from _stream_bbp_like(
            max_digits=max_digits,
            algo=key,
            chunk_size=chunk_size,
            start_pos=start_pos,
            threads=threads,
        )
    elif key == "chudnovsky":
        yield from _stream_chudnovsky(
            max_digits=max_digits,
            chunk_size=chunk_size,
            start_pos=start_pos,
        )
    elif key == "spigot":
        yield from _stream_spigot_hex(
            max_digits=max_digits,
            chunk_size=chunk_size,
            start_pos=start_pos,
        )
    else:
        raise ValueError(f"Unknown pi stream backend '{backend}'")
