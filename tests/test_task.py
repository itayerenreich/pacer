"""The Task state machine (domain only)."""

from datetime import date

import pytest

from pacer.domain import DomainRuleError, InvalidTransitionError, Task, TaskStatus


def task(**overrides) -> Task:
    return Task(**{"description": "לתאם הסעה", "owner_id": 2, "created_by_id": 1, **overrides})


def test_complete_once():
    done = task().complete()
    assert done.status is TaskStatus.DONE and done.completed_at is not None
    with pytest.raises(InvalidTransitionError, match="already done"):
        done.complete()


def test_the_deadline_changes_only_while_the_task_is_open():
    assert task().with_due_date(date(2026, 11, 1)).due_date == date(2026, 11, 1)
    with pytest.raises(DomainRuleError):
        task().complete().with_due_date(date(2026, 11, 1))
