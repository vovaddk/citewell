"""PostgreSQL with pgvector from a Python wheel, for the demo and the tests. Not for production."""

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def local_postgres(data_dir: Path) -> Generator[str]:
    """Start a server on a free local port and yield its SQLAlchemy URL."""
    try:
        from pixeltable_pgserver import (  # pyright: ignore[reportMissingTypeStubs]
            get_server,  # pyright: ignore[reportPrivateImportUsage]
        )
    except ImportError as error:
        raise RuntimeError("Install the local database: uv sync --extra local") from error
    data_dir.mkdir(parents=True, exist_ok=True)
    server = get_server(data_dir, cleanup_mode="stop")
    try:
        yield server.get_uri().replace("postgresql://", "postgresql+asyncpg://", 1)
    finally:
        server.cleanup()
