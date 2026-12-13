"""Structured log lines with a trace id, UTC time stamps and the version stamp (GIT_SHA_ENV)."""

import os
import subprocess
from contextvars import ContextVar
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import orjson

from trajanos import __version__

GIT_SHA_ENV = "TRAJANOS_GIT_SHA"  # Set at image build time; a checkout asks git instead
TRACE = ContextVar("trace", default=None)  # Set by the API per request, by the worker per job


def utc_now():
    """Current UTC time as ISO 8601 text with milliseconds."""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def log(event, **fields):
    """Print one JSON line: time, event name, trace id and the given fields."""
    # default=str: a log line never fails on a field orjson cannot write (Path, Fraction, ...)
    line = {"at": utc_now(), "event": event, "trace": TRACE.get(), **fields}
    print(orjson.dumps(line, default=str).decode(), flush=True)


@cache
def tool_version():
    """Version string "trajanos@<version>+<git sha>" for events, results and artifacts."""
    sha = os.environ.get(GIT_SHA_ENV)
    if not sha:
        try:
            result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                    text=True, cwd=Path(__file__).parent, timeout=5)
            sha = result.stdout.strip() if result.returncode == 0 else ""
        except OSError:  # No git binary (installed package without a checkout)
            sha = ""
    return f"trajanos@{__version__}+{sha or 'unknown'}"
