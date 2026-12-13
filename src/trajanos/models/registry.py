"""Model registry in REGISTRY_PATH: weights by hash, licence class enforced against PRODUCT_MODE."""

import copy
import io
import json
import os
import pickle
from pathlib import Path

import torch

from trajanos.config import MODEL_DIR, PRODUCT_MODE
from trajanos.core.errors import InvalidInput, LicenceViolation, NotFound
from trajanos.core.hashing import hash_bytes
from trajanos.core.telemetry import log, tool_version, utc_now

REGISTRY_PATH = MODEL_DIR / "registry.json"  # Index of all versions; weights live next to it

LICENCE = ("product_ok", "research_only", "unknown")  # Vocabulary of contracts section 6
LICENCE_RANK = {"product_ok": 0, "unknown": 1, "research_only": 2}  # Higher = more restrictive
STATUS = ("candidate", "validated", "released", "retired")  # Promotion order (M3)
UPDATABLE = ("calibration", "calib_metrics", "metrics", "status")  # Mutable fields, with history

# Entry of one version in the index: registry["models"][name][version] = meta
# path: weights file relative to MODEL_DIR, sha256: "sha256:<hex>" of that file
# licence: effective class (most restrictive of declared, parents and data), licence_declared
# parents: [[name, version]] teachers / initialisations, data_licences: licence classes of the data
# datasets: dataset ids, code: core.telemetry.tool_version(), created_at: UTC ISO
# metrics: dict, calibration: calibrators params or None, status: one of STATUS
# history: earlier revisions of the mutable fields (calibration, metrics, status), never deleted

_INDEX = {}  # (path, mtime_ns, size) -> parsed index, read once per version of the file
_WEIGHTS = {}  # (name, version, sha256) -> state dict, loaded once per process


def read_index():
    """Parsed index of REGISTRY_PATH ({"models": {}} before the first registration)."""
    if not REGISTRY_PATH.is_file():
        return {"models": {}}
    stat = REGISTRY_PATH.stat()
    key = (str(REGISTRY_PATH), stat.st_mtime_ns, stat.st_size)
    if key not in _INDEX:
        try:
            index = json.loads(REGISTRY_PATH.read_bytes())
        except ValueError as error:
            raise InvalidInput(f"{REGISTRY_PATH} is not JSON: {error}") from error
        _INDEX.clear()
        _INDEX[key] = index
    return _INDEX[key]


def write_index(index):
    """Write the index atomically: temp file in the same folder, then os.replace."""
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = REGISTRY_PATH.with_name(REGISTRY_PATH.name + ".tmp")
    tmp.write_text(json.dumps(index, sort_keys=True, indent=2))
    os.replace(tmp, REGISTRY_PATH)
    _INDEX.clear()


def register_model(name, version, path, meta):
    """Add a version: hash the weights, derive the effective licence, write the index atomically."""
    path = Path(path).resolve()
    declared = meta.get("licence")
    data_licences = list(meta["data_licences"]) if "data_licences" in meta else ["unknown"]
    if declared not in LICENCE or not set(data_licences) <= set(LICENCE):
        raise InvalidInput(f"licence {declared!r} and data_licences {data_licences} must come "
                           f"from {LICENCE}")
    if not path.is_file() or not path.is_relative_to(MODEL_DIR.resolve()):
        raise InvalidInput(f"weights {path} must be a file under MODEL_DIR ({MODEL_DIR})")
    index = copy.deepcopy(read_index())
    versions = index["models"].setdefault(name, {})
    if version in versions:
        raise InvalidInput(f"{name} {version} is already registered; versions are never replaced")

    # Effective licence: the most restrictive of declared, parents and data (ADR-011)
    parents = [list(parent) for parent in meta.get("parents", [])]
    licences = [declared, *data_licences]
    for parent in parents:
        if len(parent) != 2:
            raise InvalidInput(f"parent {parent} must be [name, version]")
        parent_meta = index["models"].get(parent[0], {}).get(parent[1])
        if parent_meta is None:
            raise NotFound(f"parent {parent[0]} {parent[1]} of {name} {version} is not registered")
        licences.append(parent_meta["licence"])
    effective = max(licences, key=LICENCE_RANK.get)

    entry = meta | {
        "path": path.relative_to(MODEL_DIR.resolve()).as_posix(), "sha256": hash_bytes(path),
        "licence": effective, "licence_declared": declared, "parents": parents,
        "data_licences": data_licences, "datasets": list(meta.get("datasets", [])),
        "code": tool_version(), "created_at": utc_now(), "metrics": meta.get("metrics", {}),
        "calibration": meta.get("calibration"), "status": "candidate", "history": [],
    }
    versions[version] = entry
    write_index(index)
    return entry


def model_meta(name, version=None):
    """Meta dict of a version; None = newest loadable one (released only, in product mode)."""
    versions = read_index()["models"].get(name)
    if not versions:
        raise NotFound(f"no model {name!r} in the registry")
    if version is None:
        # Product mode: newest product_ok version (newest released one once promotion exists, M3)
        loadable = [v for v, meta in versions.items()
                    if not PRODUCT_MODE or meta["licence"] == "product_ok"]
        if not loadable:
            raise NotFound(f"no version of {name} may be loaded in product mode")
        version = max(loadable, key=lambda v: (versions[v]["created_at"], v))
    if version not in versions:
        raise NotFound(f"no version {version!r} of {name}, known: {sorted(versions)}")
    return copy.deepcopy(versions[version]) | {"name": name, "version": version}


def load_weights(name, version=None):
    """State dict of a registered version after the licence and hash checks."""
    meta = model_meta(name, version)
    if PRODUCT_MODE and meta["licence"] != "product_ok":
        raise LicenceViolation(f"{name} {meta['version']} is {meta['licence']}; product mode loads "
                               f"product_ok weights only (ADR-011)")
    key = (name, meta["version"], meta["sha256"])
    if key in _WEIGHTS:
        return _WEIGHTS[key]

    # One read: the bytes that were hashed are the bytes that are loaded
    path = MODEL_DIR / meta["path"]
    if not path.is_file():
        raise NotFound(f"weights of {name} {meta['version']} missing at {path}")
    data = path.read_bytes()
    if hash_bytes(data) != meta["sha256"]:
        raise InvalidInput(f"{path} does not match its registered sha256 (tampered or stale)")
    try:
        state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as error:
        raise InvalidInput(f"{path} holds more than tensors and containers: {error}") from error

    log("model.loaded", name=name, version=meta["version"], licence=meta["licence"],
        sha256=meta["sha256"])
    _WEIGHTS[key] = state
    return state


def update_meta(name, version, fields):
    """Set calibration, metrics or status of a version, keeping the old values in history."""
    unknown = sorted(set(fields) - set(UPDATABLE))
    if unknown or fields.get("status", STATUS[0]) not in STATUS:
        raise InvalidInput(f"only {UPDATABLE} can change (status from {STATUS}), got {fields}")
    index = copy.deepcopy(read_index())
    meta = index["models"].get(name, {}).get(version)
    if meta is None:
        raise NotFound(f"no version {version!r} of {name}")
    meta["history"].append({"at": utc_now(), **{k: meta.get(k) for k in fields}})
    meta.update(fields)
    write_index(index)
    return meta


def promote(name, version, status, by, approval=None):
    """Move a version one step along STATUS: candidate -> validated -> released (-> retired)."""
    # TODO MREG-03 (M3): Promotion
    # How: only the next status in STATUS (or "retired" from any) -> else InvalidInput
    # How: validated needs metrics on the validation split and the test-run metrics recorded
    # How: released needs licence "product_ok", calibration params and an approval id (apr_...)
    # How: update_meta(name, version, {"status": status}) with by and approval in history
    # Test: TU-MREG-04
    raise NotImplementedError
