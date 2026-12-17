"""DATASETS table with licence class and allowed USES, splits, and the frozen-test guard."""

import os
from pathlib import Path

import numpy as np
import orjson

from trajanos.config import DATA_DIR, REAL_DATA_DIR
from trajanos.core.errors import (
    InvalidInput,
    LicenceViolation,
    NotFound,
    PermissionDenied,
    TrajanosError,
)
from trajanos.core.hashing import canonical_json, content_hash, hash_bytes, merkle_root
from trajanos.core.telemetry import utc_now
from trajanos.models.shards import MANIFEST, assign_split, read_manifest

REPO = Path(__file__).resolve().parents[2]
# REAL is data/real of data/README.md: case c lives at REAL / c / {original,derived,groundtruth}
# with case.yaml beside them (validation/intake.md); None: real datasets are unavailable
REAL = Path(REAL_DATA_DIR) if REAL_DATA_DIR else None
FROZEN_PATH = DATA_DIR / "frozen" / "test_sets.json"  # Contract: product code reads this file too

USES = ("training", "validation", "calibration", "test", "hyperparameter_tuning", "kd_gating",
        "office_knowledge", "evaluation", "paper_figures")
FORBIDDEN_FOR_TEST = ("training", "validation", "calibration", "hyperparameter_tuning",
                      "kd_gating", "office_knowledge")  # Plan 15: test cases never feed these
REAL_SPLITS = ("dev", "calibration", "test")  # validation/intake.md section 5; never training
# Note: proposal of validation/intake.md; fixed by VAL-03 before the first assignment
REAL_FRACTIONS = {"dev": 0.2, "calibration": 0.3, "test": 0.5}
REAL_SALT = "trajanos-real-split-v1"  # Note: fixed by VAL-03 with the fractions

# Dataset -> {"path", "licence" (models.registry.LICENCE), "uses" (subset of USES), "hash"
# (manifest or content hash, filled when frozen; None before), "kind", "group" (split unit),
# "source"}. Licence classes of external data are to be verified against their licence texts.
# Real datasets share the case root REAL and select their cases by case-id prefix through the
# validation case registry (CC- and SV- cases follow their parent).
DATASETS = {
    "synthetic_v1": {
        "path": DATA_DIR / "datasets" / "synthetic_v1", "licence": "product_ok", "uses": USES,
        "hash": None, "kind": "synthetic", "group": "building",
        "source": "research/generator, raster level"},
    "synthetic_candidates_v1": {
        "path": DATA_DIR / "datasets" / "synthetic_candidates_v1", "licence": "product_ok",
        "uses": USES, "hash": None, "kind": "synthetic", "group": "building",
        "source": "research/generator, candidate level (DAGN, Study B)"},
    "synthetic_rooms_v1": {
        "path": DATA_DIR / "datasets" / "synthetic_rooms_v1", "licence": "product_ok",
        "uses": USES, "hash": None, "kind": "synthetic", "group": "building",
        "source": "research/generator floor plans in the cubicasa5k_r2s layout "
                  "(research/datasets/synthetic_rooms.py), room stage"},
    "change_cases_v1": {
        "path": DATA_DIR / "datasets" / "change_cases_v1", "licence": "product_ok",
        "uses": ("test", "evaluation", "paper_figures"), "hash": None, "kind": "synthetic",
        "group": "building", "source": "research/generator/changes.py"},
    "fault_cases_v1": {
        "path": DATA_DIR / "datasets" / "fault_cases_v1", "licence": "product_ok",
        "uses": ("test", "evaluation", "paper_figures"), "hash": None, "kind": "synthetic",
        "group": "building", "source": "research/fault_injection/inject.py fault_set (Study C)"},
    "fixtures": {
        "path": REPO / "tests" / "fixtures", "licence": "product_ok",
        "uses": ("test", "evaluation", "paper_figures"), "hash": None, "kind": "fixture",
        "group": "fixture", "source": "tests/fixtures/README.md, hand-checked"},
    "cubicasa5k": {
        "path": DATA_DIR / "datasets" / "cubicasa5k_r2s", "licence": "research_only",
        "uses": ("training", "validation", "test", "evaluation"), "hash": None,
        "kind": "public", "group": "official_split",
        "source": "CubiCasa5K (Kalervo et al. 2019, Zenodo 2613548, CC BY-NC-SA 4.0) as "
                  "Raster2Seq preprocesses it (research/datasets/cubicasa5k.py)"},
    "resbim": {
        "path": DATA_DIR / "external" / "resbim", "licence": "unknown",
        "uses": ("evaluation",), "hash": None, "kind": "public", "group": "building",
        "source": "ResBIM; licence and terms not yet checked"},
    "real_plans": {
        "path": REAL, "licence": "unknown",
        "uses": ("calibration", "test", "evaluation"), "hash": None, "kind": "real",
        "group": "project", "source": "office archive, RP- cases (OD-03 pending)"},
    "real_applications": {
        "path": REAL, "licence": "unknown",
        "uses": ("test", "evaluation"), "hash": None, "kind": "real",
        "group": "project", "source": "complete past applications (Altantraege), BA- cases, OD-03"},
}


class FrozenTestViolation(TrajanosError):
    """A frozen test case was requested for a use that must never see it, or the set changed."""

    code = "frozen_test_violation"
    status = 403


_FROZEN = {}  # (path, mtime_ns, size) -> (entries, {dataset: frozenset of cases})
_FILE_HASHES = {}  # (path, size, mtime_ns) -> hash; dataset files are hashed once per process


def entry_of(name):
    """DATASETS entry of a name; NotFound listing the known datasets."""
    if name not in DATASETS:
        raise NotFound(f"unknown dataset {name!r}, known: {sorted(DATASETS)}")
    return DATASETS[name]


def dataset(name, use, product=False):
    """Registry entry of a dataset for one use, after the use and licence checks."""
    entry = entry_of(name)
    if use not in USES:
        raise InvalidInput(f"unknown use {use!r}, expected one of {USES}")
    if use not in entry["uses"]:
        raise PermissionDenied(f"dataset {name} may not be used for {use}; allowed: "
                               f"{entry['uses']}")
    # Research runs pass product=False; the licence then travels on as data_licences (ADR-011)
    if product and entry["licence"] != "product_ok":
        raise LicenceViolation(f"dataset {name} is {entry['licence']}; a product model needs "
                               f"product_ok data (ADR-011)")
    if entry["path"] is None:
        raise NotFound(f"dataset {name} is real data: set TRAJANOS_REAL_DATA to its secure folder")
    return entry


def dataset_hash(name):
    """Identity of a dataset: its manifest hash (shards) or the content hash of its file list."""
    path = entry_of(name)["path"]
    if path is None or not path.exists():
        raise NotFound(f"dataset {name} has no files at {path}")
    if (path / MANIFEST).is_file():
        return read_manifest(path)["hash"]

    # Other datasets: Merkle root over (relative path, file hash); caches and hidden files skipped
    hashes = []
    for file in sorted(path.rglob("*")):
        parts = file.relative_to(path).parts
        if not file.is_file() or any(p.startswith(".") or p == "__pycache__" for p in parts):
            continue
        stat = file.stat()
        key = (str(file), stat.st_size, stat.st_mtime_ns)
        if key not in _FILE_HASHES:
            _FILE_HASHES[key] = hash_bytes(file)
        hashes.append(hash_bytes(f"{'/'.join(parts)} {_FILE_HASHES[key]}".encode()))
    return merkle_root(hashes)


def split_of(name, ids, groups=None):
    """Split of every id: by building for synthetic data, by project (or office) for real data."""
    entry = entry_of(name)

    # Synthetic: the manifest of an existing dataset, the salted hash split for new buildings
    if entry["group"] == "building":
        path = entry["path"]
        known = read_manifest(path)["buildings"] if (path / MANIFEST).is_file() else {}
        return np.array([known.get(i, split) for i, split in zip(ids, assign_split(ids),
                                                                 strict=True)])

    # Real: hash of the project (or office) of each case, so a project never spans splits;
    # CC- and SV- cases carry their parent's project and so take their parent's split
    if entry["group"] == "project":
        if groups is None or len(groups) != len(ids):
            raise InvalidInput(f"real dataset {name} splits by project: pass one group per id")
        return assign_split(groups, REAL_FRACTIONS, REAL_SALT)

    raise InvalidInput(f"dataset {name} keeps its fixed split ({entry['group']}); no hash split")


def load_frozen():
    """Frozen test entries {dataset: entry} and their case sets, read once per file version."""
    if not FROZEN_PATH.is_file():
        return {}, {}
    stat = FROZEN_PATH.stat()
    key = (str(FROZEN_PATH), stat.st_mtime_ns, stat.st_size)
    if key not in _FROZEN:
        entries = orjson.loads(FROZEN_PATH.read_bytes())
        for name, entry in entries.items():
            payload = {field: value for field, value in entry.items() if field != "hash"}
            if entry.get("hash") != content_hash(payload):
                raise FrozenTestViolation(f"frozen test record of {name} has a mismatched hash")
        _FROZEN.clear()
        _FROZEN[key] = entries, {name: frozenset(e["cases"]) for name, e in entries.items()}
    return _FROZEN[key]


def freeze_test(name, case_ids, by, protocol):
    """Freeze the test cases of a dataset: write ids, dataset hash, time, person and protocol."""
    dataset(name, "test")
    if not case_ids or not by:
        raise InvalidInput("freezing needs case ids and the person who freezes")
    frozen = {"cases": sorted(set(case_ids)), "dataset_hash": dataset_hash(name),
              "frozen_at": utc_now(), "by": by, "protocol": str(protocol)}
    frozen["hash"] = content_hash(frozen)

    # A frozen set never moves: the same set again is a no-op, another set raises
    entries, _ = load_frozen()
    old = entries.get(name)
    if old is not None:
        if any(old[k] != frozen[k] for k in ("cases", "dataset_hash", "protocol")):
            raise FrozenTestViolation(f"the test set of {name} is frozen since {old['frozen_at']}; "
                                      f"a new set needs a new dataset name and protocol version")
        return old

    FROZEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = FROZEN_PATH.with_name(FROZEN_PATH.name + ".tmp")
    tmp.write_bytes(canonical_json({**entries, name: frozen}))
    os.replace(tmp, FROZEN_PATH)
    _FROZEN.clear()
    return frozen


def guard_use(name, case_ids, use):
    """Raise FrozenTestViolation if a frozen test case of the dataset is asked for a barred use."""
    if use not in USES:
        raise InvalidInput(f"unknown use {use!r}, expected one of {USES}")
    entries, cases = load_frozen()
    if name not in entries:
        return
    if use in FORBIDDEN_FOR_TEST:
        hits = sorted(cases[name].intersection(case_ids))
        if hits:
            raise FrozenTestViolation(f"{len(hits)} frozen test cases of {name} asked for {use}: "
                                      f"{hits[:10]}")
    if use == "test" and dataset_hash(name) != entries[name]["dataset_hash"]:
        raise FrozenTestViolation(f"dataset {name} changed since its test set was frozen "
                                  f"({entries[name]['frozen_at']})")
