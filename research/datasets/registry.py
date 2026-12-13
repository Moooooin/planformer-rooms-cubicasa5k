"""DATASETS table with licence class and allowed USES, splits, and the frozen-test guard."""

from pathlib import Path

from trajanos.config import DATA_DIR, REAL_DATA_DIR
from trajanos.core.errors import TrajanosError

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
        "path": DATA_DIR / "external" / "cubicasa5k", "licence": "research_only",
        "uses": ("training", "validation", "test", "evaluation"), "hash": None,
        "kind": "public", "group": "official_split",
        "source": "CubiCasa5K (Kalervo et al. 2019); licence believed CC BY-NC 4.0, to verify"},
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


def dataset(name, use, product=False):
    """Registry entry of a dataset for one use, after the use and licence checks."""
    # TODO DATA-01 (M1): Registry lookups with use and licence checks
    # How: unknown name -> core.errors.NotFound listing DATASETS; use not in USES -> InvalidInput
    # How: use not in entry["uses"] -> core.errors.PermissionDenied naming the allowed uses
    # How: product=True (data for a model meant for the product) and licence != "product_ok"
    # How:   -> core.errors.LicenceViolation (ADR-011); research runs pass product=False and
    # How:   the licence travels on as data_licences into models.registry.register_model
    # How: path None (real data not configured) -> NotFound with a hint to TRAJANOS_REAL_DATA
    # Fast: dict lookups
    # Test: TU-DATA-01, TU-DATA-02
    raise NotImplementedError


def dataset_hash(name):
    """Identity of a dataset: its manifest hash (shards) or the content hash of its file list."""
    # How: shard datasets: trajanos.models.shards.read_manifest(path)["hash"]
    # How: other datasets: core.hashing.merkle_root of hash_bytes per file, cached by mtimes
    # Fast: manifest datasets need no file hashing; others hash once per process
    # Test: TU-DATA-05
    raise NotImplementedError


def split_of(name, ids, groups=None):
    """Split of every id: by building for synthetic data, by project (or office) for real data."""
    # TODO DATA-02 (M1): Split manager by building, project and office
    # How: synthetic: the manifest's "buildings" dict if the dataset exists, else
    # How:   trajanos.models.shards.assign_split(ids) (salted hash, stable when data grows)
    # How: real: groups = project (or office for the out-of-style analysis) of each case;
    # How:   assign_split(groups, REAL_FRACTIONS, REAL_SALT) -> REAL_SPLITS names (dev /
    # How:   calibration / test), so a project never spans splits; CC- and SV- cases take their
    # How:   parent's split; intake writes the result into case.yaml "split" before freezing
    # How: public datasets keep their official split files (comparability with publications)
    # How: one logic for all: this module never re-implements the hash split of models/shards.py
    # Fast: one hash per group, vectorised assignment
    # Test: TU-DATA-03
    raise NotImplementedError


def freeze_test(name, case_ids, by, protocol):
    """Freeze the test cases of a dataset: write ids, dataset hash, time, person and protocol."""
    # TODO DATA-03 (M1): Frozen-test guard (plan 15, before the main experiments)
    # How: entry = {"cases": sorted ids, "dataset_hash": dataset_hash(name), "frozen_at": UTC,
    # How:   "by": user, "protocol": path of the study protocol, "hash": content_hash of the rest}
    # How: an existing entry with other content raises FrozenTestViolation (a new set needs a new
    # How:   dataset name and protocol version, never an overwrite)
    # How: FROZEN_PATH written atomically (temp file + os.replace), canonical JSON
    # Test: TU-DATA-04, TU-DATA-05
    raise NotImplementedError


def guard_use(name, case_ids, use):
    """Raise FrozenTestViolation if a frozen test case of the dataset is asked for a barred use."""
    # How: frozen = frozenset of the dataset's frozen cases, loaded once per process (cache by
    # How:   FROZEN_PATH mtime); nothing frozen -> return
    # How: use in FORBIDDEN_FOR_TEST and frozen & set(case_ids) -> raise listing up to 10 ids and
    # How:   the count; use "test" with a changed dataset_hash -> raise (the frozen set moved)
    # How: called by loaders.py for every load, by training, calibration and KD gating scripts,
    # How:   and mirrored in product code that reads FROZEN_PATH (office knowledge refuses them)
    # Fast: set intersection, O(len(case_ids)); the file is read once per process
    # Test: TU-DATA-04, TU-DATA-05
    raise NotImplementedError
