"""Shared test setup: a marker per test folder, the TRAJANOS_REAL_DATA gate and FX loaders."""

import json
import os
from collections import namedtuple
from pathlib import Path

import pytest

from trajanos.core.numerics.exact import to_fraction
from trajanos.core.units import KINDS as QUANTITY_KINDS

TESTS_DIR = Path(__file__).resolve().parent
FIXTURE_DIR = TESTS_DIR / "fixtures"
FIXTURES = tuple(f"FX-{n:02d}" for n in range(1, 9))
REAL_DATA_ENV = "TRAJANOS_REAL_DATA"  # Same variable as trajanos.config.REAL_DATA_DIR
DATABASE_ENV = "TRAJANOS_DATABASE_URL"  # Integration tests need a reachable PostgreSQL

# Folder under tests/ -> marker (registered in pyproject.toml, --strict-markers)
KINDS = ("unit", "property", "differential", "golden", "metamorphic", "regression",
         "incremental", "fault_injection", "integration", "e2e", "security", "validation")

# Loader functions handed to tests by the fx fixture: fx.bundle("FX-03"), fx.fixture("FX-07")
Loaders = namedtuple("Loaders", "path spec expected bundle snapshot graph fixture")

# One fixture as load_fixture returns it: name "FX-01", folder, files {name: Path}, spec dict,
# expected {value name: Fraction / nested lists of Fractions / text} and depends_on {name: tags}
Fixture = namedtuple("Fixture", "name path files spec expected depends_on")


def fixture_path(fx, name=""):
    """Folder of a fixture ("FX-03" -> tests/fixtures/fx03), or a file inside it."""
    if fx not in FIXTURES:
        raise KeyError(f"unknown fixture {fx}, expected one of {FIXTURES}")
    folder = FIXTURE_DIR / fx.lower().replace("-", "")
    return folder / name if name else folder


def load_json(fx, name):
    """Parsed JSON file of a fixture."""
    return json.loads(fixture_path(fx, name).read_text(encoding="utf-8"))


def load_spec(fx):
    """Generator input of a fixture (spec.json)."""
    return load_json(fx, "spec.json")


def load_expected(fx):
    """Hand-calculated expected results of a fixture (expected.json)."""
    return load_json(fx, "expected.json")


def load_bundle(fx):
    """State bundle of a fixture as a dict (bundle.json, core.state.bundle format)."""
    return load_json(fx, "bundle.json")


def load_snapshot(fx):
    """Snapshot of a fixture's bundle through core.state.bundle.import_bundle."""
    # Imported here so collecting tests never needs the package's optional dependencies
    from trajanos.core.state.bundle import import_bundle

    return import_bundle(load_bundle(fx))


def load_graph(fx, sheet=1):
    """CandidateGraph of one sheet of a fixture (sheet-NN.npz)."""
    from trajanos.models.perception_interface.candidates import load_graph as read_graph

    return read_graph(fixture_path(fx, f"sheet-{sheet:02d}.npz"))


def exact_values(value, name):
    """Fraction of an exact string, or nested lists of them; JSON numbers are refused."""
    if isinstance(value, list):
        return [exact_values(item, name) for item in value]
    if not isinstance(value, str):
        raise ValueError(f"{name}: {value!r} is not an exact string")
    return to_fraction(value)


def load_fixture(fx):
    """Paths, spec and expected values (exact strings as Fractions) of a fixture ("FX-01")."""
    folder = fixture_path(fx)
    files = {file.name: file for file in sorted(folder.iterdir()) if file.is_file()}

    # Expected values: quantity kinds of core.units.KINDS become Fractions, text stays a str
    expected, depends_on = {}, {}
    for name, record in load_expected(fx)["values"].items():
        kind, unit = record["kind"], record["unit"]
        if kind == "text" and unit == "1":
            expected[name] = record["value"]
        elif QUANTITY_KINDS.get(kind) == unit:
            expected[name] = exact_values(record["value"], f"{fx} {name}")
        else:
            raise ValueError(f"{fx} {name}: kind {kind!r} with unit {unit!r} is neither text nor "
                             f"a quantity kind of core.units.KINDS")
        depends_on[name] = tuple(record.get("depends_on", ()))
    return Fixture(fx, folder, files, load_spec(fx), expected, depends_on)


def pytest_collection_modifyitems(config, items):
    """Mark every test with its folder's kind; skip real-data tests unless the variable is set."""
    real_data = bool(os.environ.get(REAL_DATA_ENV))
    skip_real = pytest.mark.skip(reason=f"{REAL_DATA_ENV} not set (real data never runs in CI)")
    for item in items:
        path = item.path.resolve()
        if not path.is_relative_to(TESTS_DIR):
            continue
        kind = path.relative_to(TESTS_DIR).parts[0]
        kind = kind if kind in KINDS else None
        if kind:
            item.add_marker(getattr(pytest.mark, kind))
        if kind == "validation" and not real_data:
            item.add_marker(skip_real)


@pytest.fixture
def fx():
    """Fixture loaders: fx.path, .spec, .expected, .bundle, .snapshot, .graph and .fixture."""
    return Loaders(fixture_path, load_spec, load_expected, load_bundle, load_snapshot, load_graph,
                   load_fixture)


@pytest.fixture(scope="session")
def pg_template():
    """URL of a migrated template database, created once per test session."""
    # TODO ENV-04 (M1): Database and API fixtures for integration and security tests
    # How: os.environ.get(DATABASE_ENV) unset or unreachable -> pytest.skip (unit runs need none)
    # How: CREATE DATABASE trajanos_test_template; infra/migrate.py migrate(url) on it once
    # How: pg_database below, api_client and api_client_pg belong to this task
    # Fast: migrations run once per session; tests clone the template (no DDL per test)
    # Test: TN-ENV-15
    raise NotImplementedError


@pytest.fixture
def pg_database(pg_template):
    """URL of a fresh database per test module, cloned from the template, dropped afterwards."""
    # How: CREATE DATABASE trajanos_test_<uuid> TEMPLATE trajanos_test_template (file copy,
    # How:   well under a second); yield its URL; DROP DATABASE ... WITH (FORCE) at teardown
    # Fast: template clone instead of re-running migrations
    # Test: TN-ENV-15
    raise NotImplementedError


@pytest.fixture
def api_client(monkeypatch):
    """FastAPI TestClient on a memory:// store with seeded tenants, users and dev tokens."""
    # How: monkeypatch TRAJANOS_STORE_URL=memory://, TRAJANOS_AUTH_MODE=dev and a test secret
    # How:   before importing trajanos.config (reload it), then apps.api.main.create_app()
    # How: with fastapi.testclient.TestClient(app) as client (runs the lifespan, as the FastAPI
    # How:   testing docs show): seed two tenants with one user per role into the memory store
    # How:   and yield (client, tokens) where tokens[(tenant, role)] is a signed dev token
    # How: api_client_pg: the same against pg_database for the PostgreSQL variants
    # Fast: memory store per test, no network; the app factory runs once per test
    # Test: TN-ENV-15
    raise NotImplementedError
