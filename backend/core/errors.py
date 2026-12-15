"""Domain exception hierarchy for JARVIS AI 3.0."""


class JarvisError(Exception):
    """Base application error."""


class InvalidStateTransitionError(JarvisError):
    """Raised when an invalid assistant state transition is attempted."""


class PermissionDeniedError(JarvisError):
    """Raised when an action violates security or confirmation policy."""


class ToolExecutionError(JarvisError):
    """Raised when an authorized tool fails during execution."""
