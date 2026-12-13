"""Canonical JSON and SHA-256 hashes of records, files and sets of hashes."""


def canonical_json(obj):
    """Deterministic JSON bytes of a record."""
    # TODO CORE-02 (M0): Canonical JSON and content hashes
    # How: orjson.dumps(obj, option=orjson.OPT_SORT_KEYS, default=encode_exact)
    # How: encode_exact writes a Fraction as "3.26" if it is a finite decimal, else as "7/3"
    # How: nan and inf raise InvalidInput (no canonical form); tuples are written as lists
    # Fast: orjson does the traversal, no Python-level walk over the record
    # Test: TU-CORE-02, TP-CORE-01
    raise NotImplementedError


def content_hash(obj):
    """Hash "sha256:<hex>" of the canonical JSON of a record."""
    # How: hash_bytes(canonical_json(obj))
    raise NotImplementedError


def hash_bytes(data):
    """Hash "sha256:<hex>" of bytes, or of a file given as a Path."""
    # How: hashlib.sha256(data); for a Path hashlib.file_digest(open(path, "rb"), "sha256")
    # Fast: files are streamed, never read into memory at once
    raise NotImplementedError


def merkle_root(hashes):
    """One hash for a set of hashes, independent of the order they are given in."""
    # TODO CORE-03 (M0): Hash of a snapshot or package from the hashes of its parts
    # How: sort the hex strings, hash neighbouring pairs level by level until one remains
    # How: an empty set gives the hash of b""; an odd last element is carried up unchanged
    # Fast: callers cache leaf hashes per object revision, so only changed objects are rehashed
    # Test: TU-CORE-03
    raise NotImplementedError
