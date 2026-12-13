"""Canonical JSON and SHA-256 hashes of records, files and sets of hashes."""

import hashlib
import json
from fractions import Fraction
from pathlib import Path

from trajanos.core.errors import InvalidInput


def canonical_json(obj):
    """Deterministic JSON bytes of a record."""
    # Not orjson: it writes nan and inf as null instead of raising
    try:
        text = json.dumps(obj, ensure_ascii=False, allow_nan=False, default=encode_exact,
                          separators=(",", ":"), sort_keys=True)
        return text.encode()
    except ValueError as error:
        raise InvalidInput(f"record has no canonical JSON form: {error}") from error


def encode_exact(x):
    """JSON string of a Fraction: "3.26" if it is a finite decimal, else "7/3"."""
    if not isinstance(x, Fraction):
        raise TypeError(f"{type(x).__name__} is not JSON serializable")

    # Finite decimal <-> denominator 2^a 5^b, written with max(a, b) digits after the point
    rest, twos, fives = x.denominator, 0, 0
    while rest % 2 == 0:
        rest, twos = rest // 2, twos + 1
    while rest % 5 == 0:
        rest, fives = rest // 5, fives + 1
    if rest != 1:
        return f"{x.numerator}/{x.denominator}"

    digits = max(twos, fives)
    sign = "-" if x < 0 else ""
    whole, frac = divmod(abs(x.numerator) * 10**digits // x.denominator, 10**digits)
    return f"{sign}{whole}.{frac:0{digits}d}" if digits else f"{sign}{whole}"


def content_hash(obj):
    """Hash "sha256:<hex>" of the canonical JSON of a record."""
    return hash_bytes(canonical_json(obj))


def hash_bytes(data):
    """Hash "sha256:<hex>" of bytes, or of a file given as a Path."""
    if isinstance(data, Path):
        with data.open("rb") as file:
            return f"sha256:{hashlib.file_digest(file, 'sha256').hexdigest()}"  # Streamed
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def merkle_root(hashes):
    """One hash for a set of hashes, independent of the order they are given in."""
    level = sorted(hashes)
    if not level:
        return hash_bytes(b"")

    # Hash neighbouring pairs level by level, an odd last element is carried up unchanged
    while len(level) > 1:
        carry = level[-1:] if len(level) % 2 else []
        pairs = zip(level[0::2], level[1::2], strict=False)
        level = [hash_bytes(f"{a}{b}".encode()) for a, b in pairs] + carry
    return level[0]
