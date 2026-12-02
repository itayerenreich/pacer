"""remove staff meetings

Revision ID: d2e5f8a41c63
Revises: a3f9c2d17e54
Create Date: 2026-12-02 22:00:00.000000

The staff-meeting feature was removed (decision 2026-12-02): its three tables go, and so does the
link from a task to the meeting it came from. Tasks themselves stay, including the ones that were
approved from a meeting: from now on they are ordinary tasks.

The downgrade brings the tables and the column back EMPTY: the meetings and proposals that were
deleted here cannot be restored.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'd2e5f8a41c63'
down_revision: Union[str, Sequence[str], None] = 'a3f9c2d17e54'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.drop_constraint('tasks_source_meeting_id_fkey', 'tasks', type_='foreignkey')  # PostgreSQL's default name
    op.drop_index(op.f('ix_tasks_source_meeting_id'), table_name='tasks')
    op.drop_column('tasks', 'source_meeting_id')
    op.drop_index(op.f('ix_proposed_tasks_meeting_id'), table_name='proposed_tasks')
    op.drop_table('proposed_tasks')
    op.drop_table('meeting_participants')
    op.drop_index(op.f('ix_staff_meetings_status'), table_name='staff_meetings')
    op.drop_table('staff_meetings')


def downgrade() -> None:
    """Downgrade schema."""
    op.create_table('staff_meetings',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('title', sa.String(length=200), nullable=False),
    sa.Column('held_on', sa.Date(), nullable=False),
    sa.Column('created_by_id', sa.Integer(), nullable=False),
    sa.Column('status', sa.String(length=30), nullable=False),
    sa.Column('transcript', sa.Text(), nullable=False),
    sa.Column('anonymized_transcript', sa.Text(), nullable=True),
    sa.Column('summary', sa.Text(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['created_by_id'], ['staff_members.id'], ),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_staff_meetings_status'), 'staff_meetings', ['status'], unique=False)
    op.create_table('meeting_participants',
    sa.Column('meeting_id', sa.Integer(), nullable=False),
    sa.Column('staff_id', sa.Integer(), nullable=False),
    sa.ForeignKeyConstraint(['meeting_id'], ['staff_meetings.id'], ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['staff_id'], ['staff_members.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('meeting_id', 'staff_id')
    )
    op.create_table('proposed_tasks',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('meeting_id', sa.Integer(), nullable=False),
    sa.Column('description', sa.String(length=300), nullable=False),
    sa.Column('owner_id', sa.Integer(), nullable=True),
    sa.Column('due_date', sa.Date(), nullable=True),
    sa.Column('status', sa.String(length=20), nullable=False),
    sa.Column('decided_by_id', sa.Integer(), nullable=True),
    sa.Column('decided_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('task_id', sa.Integer(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['decided_by_id'], ['staff_members.id'], ),
    sa.ForeignKeyConstraint(['meeting_id'], ['staff_meetings.id'], ),
    sa.ForeignKeyConstraint(['owner_id'], ['staff_members.id'], ),
    sa.ForeignKeyConstraint(['task_id'], ['tasks.id'], ),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_proposed_tasks_meeting_id'), 'proposed_tasks', ['meeting_id'], unique=False)
    op.add_column('tasks', sa.Column('source_meeting_id', sa.Integer(), nullable=True))
    op.create_index(op.f('ix_tasks_source_meeting_id'), 'tasks', ['source_meeting_id'], unique=False)
    op.create_foreign_key('tasks_source_meeting_id_fkey', 'tasks', 'staff_meetings', ['source_meeting_id'], ['id'])
