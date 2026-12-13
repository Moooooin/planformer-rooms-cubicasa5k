"""JSON state bundles for fixtures and exchange, and the merkle state hash approvals bind."""

BUNDLE_FORMAT = "trajanos.bundle"
LEAF_CACHE_SIZE = 200_000  # Object hashes kept per process, keyed by obj id with an identity check


def export_bundle(snapshot):
    """Plain dict of a snapshot: format, schema version, project, version, objects sorted by id."""
    # TODO STATE-09 (M1): Bundle export and import for fixtures FX-01 to FX-08
    # How: {"format": BUNDLE_FORMAT, "schema": schema.SCHEMA_VERSION, "project", "version",
    # How:  "hash": snapshot.hash, "objects": [snapshot.objects[i] for i in sorted(objects)]}
    # How: written to disk with core.hashing.canonical_json, so a bundle file is byte-stable
    # How: import_bundle and bundle_changes below belong to this task
    # Fast: no copies of the obj dicts; canonical_json serialises in one C-level json.dumps call
    # Test: TU-STATE-10, TP-STATE-03
    raise NotImplementedError


def import_bundle(data):
    """Snapshot from a bundle dict (outside input: every object is validated)."""
    # How: format and schema checked; schema.validate_object on every object; duplicate ids raise
    # How: snapshot.make_snapshot(data["project"], data["version"], objects,
    # How:   content_hash({"project": ..., "objects": data["objects"]}))
    # How: the hash is recomputed from content, never trusted from the file
    # Fast: one pass over the objects
    # Test: TU-STATE-10, TP-STATE-03
    raise NotImplementedError


def bundle_changes(data):
    """Put changes that load a bundle into an empty project through the gateway."""
    # How: [{"op": "put", "object": obj} for obj in data["objects"]] after import_bundle(data)
    # How: committed with the core action "commit_changes" (core/runtime/actions.py)
    # Fast: one commit, revisions inserted by COPY
    # Test: TU-STATE-10
    raise NotImplementedError


def state_hash(snapshot, ids=None):
    """Path-independent merkle hash of the objects (all, or the given ids) of a snapshot."""
    # TODO STATE-13 (M3): Merkle state hash for approvals and released packages
    # How: leaves = core.hashing.content_hash(obj) per object, from a leaf cache keyed by obj id
    # How:   holding (obj, hash): reuse only if the cached obj `is` the current obj dict
    # How: core.hashing.merkle_root(leaves) (order independent); ids=None -> all objects
    # How: memoised per (snapshot.hash, hash of the sorted ids) in a small dict
    # How: unlike Snapshot.hash this depends on content only, so two histories that reach the same
    # How:   objects bind the same approval hash
    # Fast: only objects changed since the last call are rehashed (structural sharing); cold
    # Fast: start can seed leaves from object_revisions.obj_hash
    # Test: TU-STATE-13
    raise NotImplementedError
