"""Session persistence exception types."""


class SessionOwnershipError(ValueError):
    """Raised when a user tries to activate a session owned by another user."""
