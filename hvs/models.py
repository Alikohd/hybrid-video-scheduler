from enum import Enum


class JobState(str, Enum):
    CREATED = "CREATED"
    QUEUED = "QUEUED"
    ASSIGNED = "ASSIGNED"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"


TRANSITIONS: dict[JobState, set[JobState]] = {
    JobState.CREATED: {JobState.QUEUED, JobState.FAILED},
    JobState.QUEUED: {JobState.ASSIGNED},
    JobState.ASSIGNED: {JobState.RUNNING, JobState.QUEUED},
    JobState.RUNNING: {JobState.DONE, JobState.QUEUED, JobState.FAILED},
    JobState.DONE: set(),
    JobState.FAILED: set(),
}

TERMINAL_STATES = {JobState.DONE, JobState.FAILED}

STATE_TIMESTAMPS = {
    JobState.QUEUED: "queued_at",
    JobState.ASSIGNED: "assigned_at",
    JobState.RUNNING: "started_at",
    JobState.DONE: "finished_at",
    JobState.FAILED: "finished_at",
}


class InvalidTransition(Exception):
    pass
