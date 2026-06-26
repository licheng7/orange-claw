"""Constants shared by Gateway scheduled task components."""

DEFAULT_SHARD_COUNT = 1024
DEFAULT_MAX_LIFETIME_DAYS = 90
DEFAULT_RUNS_RETENTION_DAYS = 30
DEFAULT_RETRY_POLICY = {
    "max_attempts": 3,
    "backoff_seconds": [30, 120, 600],
}
# Delay applied when a claim is released because a dependency (e.g. the Gateway) was
# temporarily unavailable. It pushes next_fire_at into the near future so the task is not
# re-claimed within the same poll batch (a within-tick retry storm) and instead retries on a
# later tick once the dependency may have recovered. This does NOT consume the retry budget.
INFRA_RETRY_BACKOFF_SECONDS = 60

SCHEDULE_TYPE_ONCE = "once"
SCHEDULE_TYPE_RECURRING = "recurring"

RECURRENCE_KIND_DAILY = "daily"
RECURRENCE_KIND_HOURLY = "hourly"
RECURRENCE_KIND_WEEKLY = "weekly"
RECURRENCE_KIND_MONTHLY = "monthly"
RECURRENCE_KINDS = {
    RECURRENCE_KIND_DAILY,
    RECURRENCE_KIND_HOURLY,
    RECURRENCE_KIND_WEEKLY,
    RECURRENCE_KIND_MONTHLY,
}

TASK_STATUS_ACTIVE = "active"
TASK_STATUS_PAUSED = "paused"
TASK_STATUS_COMPLETED = "completed"
TASK_STATUS_CANCELED = "canceled"
TASK_STATUS_EXPIRED = "expired"
SCHEDULED_TASK_PRECONDITION_FAILED = "Scheduled task precondition failed."

RUN_STATUS_CLAIMED = "claimed"
RUN_STATUS_RUNNING = "running"
RUN_STATUS_SUCCEEDED = "succeeded"
RUN_STATUS_FAILED = "failed"
RUN_STATUS_RETRYING = "retrying"
RUN_STATUS_DEAD_LETTER = "dead_letter"
AGENT_OUTPUT_PREVIEW_CHARS = 500
LOST_LOCK_ERROR_MESSAGE = "Scheduled task lock was lost before completion."
ORPHANED_RUN_ERROR_MESSAGE = "Run was reaped after being abandoned by a crashed worker."
