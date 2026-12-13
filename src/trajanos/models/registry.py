"""Model registry in REGISTRY_PATH: weights by hash, licence class enforced against PRODUCT_MODE."""

from trajanos.config import MODEL_DIR

REGISTRY_PATH = MODEL_DIR / "registry.json"  # Index of all versions; weights live next to it

LICENCE = ("product_ok", "research_only", "unknown")  # Vocabulary of contracts section 6
LICENCE_RANK = {"product_ok": 0, "unknown": 1, "research_only": 2}  # Higher = more restrictive
STATUS = ("candidate", "validated", "released", "retired")  # Promotion order (M3)

# Entry of one version in the index: registry["models"][name][version] = meta
# path: weights file relative to MODEL_DIR, sha256: "sha256:<hex>" of that file
# licence: effective class (most restrictive of declared, parents and data), licence_declared
# parents: [[name, version]] teachers / initialisations, data_licences: licence classes of the data
# datasets: dataset ids, code: core.telemetry.tool_version(), created_at: UTC ISO
# metrics: dict, calibration: calibrators params or None, status: one of STATUS
# history: earlier revisions of the mutable fields (calibration, metrics, status), never deleted


def register_model(name, version, path, meta):
    """Add a version: hash the weights, derive the effective licence, write the index atomically."""
    # TODO MREG-01 (M1): Registration with hash and licence inheritance
    # How: meta["licence"] not in LICENCE -> core.errors.InvalidInput; existing version -> raise
    # How: effective = max by LICENCE_RANK of declared, every parent's effective licence and
    # How: every entry of meta["data_licences"] (a student of a research_only teacher stays
    # How: research_only, ADR-011); missing data_licences counts as "unknown"
    # How: sha256 = core.hashing.hash_bytes(path) (streamed); path stored relative to MODEL_DIR
    # How: index read -> entry added with status "candidate" -> json.dumps(sort_keys=True) to a
    # How: temp file in the same folder -> os.replace (atomic; readers never see half a file)
    # Fast: the weights are hashed once here, never re-read for the index
    # Test: TU-MREG-01, TU-MREG-03, TS-MREG-02
    raise NotImplementedError


def model_meta(name, version=None):
    """Meta dict of a version; None = newest loadable one (released only, in product mode)."""
    # How: read the index (cached by file mtime); versions ordered by created_at
    # How: PRODUCT_MODE and no version given: newest with status "released" (M3; before M3 the
    # How: newest "product_ok" entry); unknown name or version -> core.errors.NotFound
    # Test: TU-MREG-01
    raise NotImplementedError


def load_weights(name, version=None):
    """State dict of a registered version after the licence and hash checks."""
    # TODO MREG-02 (M1): Licence firewall and integrity check on load
    # How: meta = model_meta(name, version)
    # How: trajanos.config.PRODUCT_MODE and meta["licence"] != "product_ok" ->
    # How: core.errors.LicenceViolation, raised before the file is opened
    # How: core.hashing.hash_bytes(path) != meta["sha256"] -> InvalidInput (tampered or stale file)
    # How: torch.load(path, map_location="cpu", weights_only=True) (no code from pickles)
    # How: core.telemetry.log("model.loaded", name=, version=, licence=, sha256=)
    # How: cached in a module-level dict by (name, version, sha256): one load per process
    # Fast: hash streamed once per process; later calls return the cached state dict
    # Test: TU-MREG-01, TU-MREG-02, TS-MREG-01, TS-MREG-03
    raise NotImplementedError


def update_meta(name, version, fields):
    """Set calibration, metrics or status of a version, keeping the old values in history."""
    # How: allowed keys: "calibration", "calib_metrics", "metrics", "status"; others -> InvalidInput
    # How: old values appended to meta["history"] with a timestamp; atomic write as above
    # Test: TU-MREG-04
    raise NotImplementedError


def promote(name, version, status, by, approval=None):
    """Move a version one step along STATUS: candidate -> validated -> released (-> retired)."""
    # TODO MREG-03 (M3): Promotion
    # How: only the next status in STATUS (or "retired" from any) -> else InvalidInput
    # How: validated needs metrics on the validation split and the test-run metrics recorded
    # How: released needs licence "product_ok", calibration params and an approval id (apr_...)
    # How: update_meta(name, version, {"status": status}) with by and approval in history
    # Test: TU-MREG-04
    raise NotImplementedError
