"""Alembic environment. ``citewell migrate`` passes an open connection in the attributes."""

from alembic import context

from citewell.models import Base

context.configure(connection=context.config.attributes["connection"], target_metadata=Base.metadata)
with context.begin_transaction():
    context.run_migrations()
