"""Constants for Gateway user, session, and input audit persistence."""

ACTIVE_SESSION_STATUS = "active"
INVALID_SESSION_STATUS = "invalid"
INPUT_STATUS_QUEUED = "queued"
INPUT_STATUS_SUCCEEDED = "succeeded"
INPUT_STATUS_FAILED = "failed"
INPUT_STATUS_CANCELED = "canceled"
INPUT_STATUS_WAITING_FOR_USER = "waiting_for_user"
DEFAULT_SESSION_ID = "default"
ONBOARDING_NOT_STARTED = "not_started"
ONBOARDING_IN_PROGRESS = "in_progress"
ONBOARDING_COMPLETED = "completed"
ONBOARDING_DEFERRED = "deferred"
ONBOARDING_PENDING_NORMALIZATION = "pending_normalization"
ONBOARDING_INITIAL_STEP = "greeting"
INPUT_TEXT_LIMIT = 300
INPUT_TEXT_EDGE_LIMIT = 150
INPUT_TEXT_TRUNCATION_MARKER = "\n\t ... \n\t"


