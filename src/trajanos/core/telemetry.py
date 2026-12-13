"""Structured log lines with a trace id, and the version string stamped on every result."""


def log(event, **fields):
    """Print one JSON line: time, event name, trace id and the given fields."""
    # TODO CORE-04 (M1): Structured logging without the logging module
    # How: trace id lives in a contextvars.ContextVar, set by the API per request and by the
    # How: worker per job, and is passed on inside job payloads
    # How: print(orjson.dumps({"at": utc iso, "event": event, "trace": trace, **fields}).decode())
    # Fast: one print per event; nothing is formatted when a field is never read
    # Test: TU-CORE-04
    raise NotImplementedError


def tool_version():
    """Version string "trajanos@<version>+<git sha>" for events, results and artifacts."""
    # TODO CORE-05 (M1): Tool version stamp
    # How: package __version__ plus the sha from the TRAJANOS_GIT_SHA variable set at build time,
    # How: falling back to `git rev-parse --short HEAD` in a checkout; computed once at import
    # Test: TU-CORE-04
    raise NotImplementedError
