"""Persistence for tasks."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from pacer.domain import Task

from ._mapping import row_values
from .tables import TaskRow


class TaskRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def add(self, task: Task) -> Task:
        row = TaskRow(**row_values(task))
        self._session.add(row)
        self._session.flush()
        return task.model_copy(update={"id": row.id})

    def get(self, task_id: int) -> Task | None:
        row = self._session.get(TaskRow, task_id)
        return None if row is None else Task.model_validate(row, from_attributes=True)

    def update(self, task: Task) -> Task:
        row = self._session.get(TaskRow, task.id)
        if row is None:
            raise LookupError(f"Task {task.id} does not exist")
        for column, value in row_values(task).items():
            setattr(row, column, value)
        self._session.flush()
        return task

    def list_by_owner(self, owner_id: int) -> list[Task]:
        rows = self._session.scalars(select(TaskRow).where(TaskRow.owner_id == owner_id).order_by(TaskRow.id))
        return [Task.model_validate(row, from_attributes=True) for row in rows]

    def list_by_trainee(self, trainee_id: int) -> list[Task]:
        rows = self._session.scalars(select(TaskRow).where(TaskRow.trainee_id == trainee_id).order_by(TaskRow.id))
        return [Task.model_validate(row, from_attributes=True) for row in rows]

    def list_all(self) -> list[Task]:
        rows = self._session.scalars(select(TaskRow).order_by(TaskRow.id))
        return [Task.model_validate(row, from_attributes=True) for row in rows]

    def delete(self, task_id: int) -> None:
        row = self._session.get(TaskRow, task_id)
        if row is not None:
            self._session.delete(row)
            self._session.flush()
