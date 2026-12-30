"""Custom domain exceptions for Harbourline Complaint Desk Copilot."""


class HarbourlineError(Exception):
    """Base application exception."""


class GuardrailViolationError(HarbourlineError):
    """Raised when a user request or SQL query violates safety rules."""


class UnsafeSQLError(GuardrailViolationError):
    """Raised when a non-SELECT or unsafe SQL statement is rejected."""


class ComplaintNotFoundError(HarbourlineError):
    """Raised when a requested complaint_id does not exist."""


class ArtifactMissingError(HarbourlineError):
    """Raised when a required trained model or FAISS index is not available."""


class LeakageError(HarbourlineError):
    """Raised if post-response leakage columns enter a model feature matrix."""
