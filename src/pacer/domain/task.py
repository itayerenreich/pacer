"""Tasks: something one staff member has to do, written by hand.

    Task:   open -> done

A staff member writes a task for themselves, or the manager writes one for anyone. A task may have
a deadline, and may be about one trainee (then it also shows in that trainee's profile).
"""

from datetime import UTC, date, datetime
from typing import Self

from pydantic import AwareDatetime, ConfigDict, Field, model_validator

from .entity import Entity
from .enums import TaskStatus
from .errors import DomainRuleError
from .state import require_transition

T = TaskStatus

TASK_TRANSITIONS: dict[TaskStatus, frozenset[TaskStatus]] = {
    T.OPEN: frozenset({T.DONE}),
    T.DONE: frozenset(),
}

DESCRIPTION_MAX_LENGTH = 300


def _now() -> datetime:
    return datetime.now(UTC)


class Task(Entity):
    """A task owned by one staff member: written by them for themselves, or by the manager for anyone."""

    model_config = ConfigDict(validate_assignment=True)

    description: str = Field(min_length=5, max_length=DESCRIPTION_MAX_LENGTH)
    owner_id: int
    due_date: date | None = None
    status: TaskStatus = TaskStatus.OPEN
    created_by_id: int  # whoever wrote it: the owner, or the manager
    trainee_id: int | None = None  # the trainee it is about, if any: shown in their profile too
    created_at: AwareDatetime = Field(default_factory=_now)
    completed_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def check_completion(self) -> Self:
        if (self.status is T.DONE) != (self.completed_at is not None):
            raise ValueError("A done task has a completion time; an open one does not")
        return self

    def complete(self) -> Self:
        require_transition(TASK_TRANSITIONS, self.status, T.DONE, "task")
        return self.model_validate({**self.model_dump(), "status": T.DONE, "completed_at": _now()})

    def with_due_date(self, due_date: date | None) -> Self:
        """A new deadline (or none). Only while the task is open: a done task's history stays as it was."""
        if self.status is not T.OPEN:
            raise DomainRuleError(f"Task {self.id} is {self.status}: its deadline no longer changes")
        return self.model_validate({**self.model_dump(), "due_date": due_date})
