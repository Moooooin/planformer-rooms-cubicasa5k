"""Exceptions of the product, each with a stable code and the HTTP status the API answers with."""


class TrajanosError(Exception):
    """Base of every error raised on purpose."""

    code = "error"
    status = 500


class InvalidInput(TrajanosError):
    """Outside input failed a boundary check."""

    code = "invalid_input"
    status = 422


class NotFound(TrajanosError):
    """The requested project, object, version or artifact does not exist for this tenant."""

    code = "not_found"
    status = 404


class VersionConflict(TrajanosError):
    """The state moved on since the expected version."""

    code = "version_conflict"
    status = 409


class PermissionDenied(TrajanosError):
    """The actor lacks a permission or belongs to another tenant."""

    code = "permission_denied"
    status = 403


class Unsupported(TrajanosError):
    """The capability is outside the capability matrix and is reported as open."""

    code = "unsupported"
    status = 422


class UnconfirmedInput(TrajanosError):
    """An authoritative step was asked to use a value nobody has confirmed."""

    code = "unconfirmed_input"
    status = 409


class NumericalFailure(TrajanosError):
    """A factorisation, bound or check did not reach the required quality."""

    code = "numerical_failure"
    status = 500


class LicenceViolation(TrajanosError):
    """Research-only or unknown-licence weights or data were requested in product mode."""

    code = "licence_violation"
    status = 403


class GateBlocked(TrajanosError):
    """A release or authoritative commit was stopped by open critical findings."""

    code = "gate_blocked"
    status = 409
