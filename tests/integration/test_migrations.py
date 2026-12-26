from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Connection, inspect

from citewell.config import Settings
from citewell.db import make_engine
from citewell.migrate import alembic_config, upgrade
from citewell.models import Base


async def test_migrations_match_the_models_and_can_be_undone(settings: Settings) -> None:
    engine = make_engine(settings)

    def difference(connection: Connection) -> list[object]:
        context = MigrationContext.configure(connection, opts={"compare_type": True})
        return list(compare_metadata(context, Base.metadata))

    def down(connection: Connection) -> list[str]:
        command.downgrade(alembic_config(connection), "base")
        return inspect(connection).get_table_names()

    async with engine.begin() as connection:
        assert await connection.run_sync(difference) == []
        assert await connection.run_sync(down) == ["alembic_version"]
    await upgrade(engine)
    await upgrade(engine)  # nothing to do the second time
    async with engine.begin() as connection:
        assert await connection.run_sync(difference) == []
    await engine.dispose()
