"""One PostgreSQL per test run, one database per test (copied from a migrated template)."""

import os
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from dataclasses import dataclass
from pathlib import Path

import httpx2
import pytest
from sqlalchemy import make_url, text
from sqlalchemy.ext.asyncio import create_async_engine

from citewell import accounts
from citewell.api.app import create_app
from citewell.config import Settings
from citewell.db import Sessions, make_engine, make_sessions
from citewell.documents import store_upload
from citewell.embeddings import HashingEmbedder
from citewell.localdb import local_postgres
from citewell.migrate import upgrade
from citewell.models import Role
from citewell.security import Principal
from citewell.stub import Reply, quote_best_sentence, stub_client
from citewell.worker import Worker


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        folder = item.path.parent.name
        if folder in {"integration", "browser"}:
            item.add_marker(folder)


@pytest.fixture(scope="session")
def server_url(tmp_path_factory: pytest.TempPathFactory) -> Generator[str]:
    if url := os.environ.get("CITEWELL_TEST_DATABASE_URL"):
        yield url
        return
    with local_postgres(tmp_path_factory.mktemp("postgres") / "db") as url:
        yield url


async def _admin(server_url: str, statement: str) -> None:
    engine = create_async_engine(server_url, isolation_level="AUTOCOMMIT")
    async with engine.connect() as connection:
        await connection.execute(text(statement))
    await engine.dispose()


def _with_database(server_url: str, name: str) -> str:
    return make_url(server_url).set(database=name).render_as_string(hide_password=False)


@pytest.fixture(scope="session")
async def template(server_url: str) -> AsyncGenerator[str]:
    name = f"template_{uuid.uuid4().hex[:12]}"
    await _admin(server_url, f"CREATE DATABASE {name}")
    engine = create_async_engine(_with_database(server_url, name))
    await upgrade(engine)
    await engine.dispose()
    yield name
    await _admin(server_url, f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture
async def settings(server_url: str, template: str) -> AsyncGenerator[Settings]:
    name = f"test_{uuid.uuid4().hex[:12]}"
    await _admin(server_url, f"CREATE DATABASE {name} TEMPLATE {template}")
    yield Settings(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        database_url=_with_database(server_url, name),
        embedder="hashing",
        answers="stub",
        worker_poll_s=0.05,
        job_backoff_s=0.0,
        questions_per_minute=100,
    )
    await _admin(server_url, f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture
async def sessions(settings: Settings) -> AsyncGenerator[Sessions]:
    engine = make_engine(settings)
    yield make_sessions(engine)
    await engine.dispose()


@dataclass(frozen=True, slots=True)
class Member:
    key: str
    principal: Principal

    @property
    def headers(self) -> dict[str, str]:
        return {"authorization": f"Bearer {self.key}"}


@dataclass(frozen=True, slots=True)
class Space:
    """A workspace with one member per role."""

    admin: Member
    editor: Member
    viewer: Member


type MakeSpace = Callable[[str], Awaitable[Space]]


@pytest.fixture
def make_space(sessions: Sessions) -> MakeSpace:
    async def make(name: str) -> Space:
        async with sessions.begin() as session:
            key = await accounts.create_workspace(session, name, f"admin@{name}.example")
            principal = await accounts.authenticate(session, key)
            assert principal
            admin = Member(key, principal)
            others: list[Member] = []
            for role in (Role.EDITOR, Role.VIEWER):
                user = await accounts.set_member(
                    session, principal, f"{role.value}@{name}.example", role
                )
                key, _ = accounts.add_key(session, principal.workspace_id, user, "test", role)
                await session.flush()
                member = await accounts.authenticate(session, key)
                assert member
                others.append(Member(key, member))
        return Space(admin, *others)

    return make


@pytest.fixture
async def space(make_space: MakeSpace) -> Space:
    return await make_space("acme")


@pytest.fixture
def worker(sessions: Sessions, settings: Settings) -> Worker:
    return Worker(sessions, HashingEmbedder(), settings)


type Ingest = Callable[[Principal, str, str], Awaitable[uuid.UUID]]


@pytest.fixture
def ingest(sessions: Sessions, worker: Worker) -> Ingest:
    """Upload a Markdown text and run the worker until the queue is empty."""

    async def run(principal: Principal, name: str, content: str) -> uuid.UUID:
        async with sessions.begin() as session:
            upload = await store_upload(session, principal, name, content.encode())
        while await worker.run_once():
            pass
        return upload.document_id

    return run


type Connect = Callable[..., Awaitable[httpx2.AsyncClient]]


@pytest.fixture
async def connect(settings: Settings) -> AsyncGenerator[Connect]:
    """An in-process client. ``reply`` scripts what "Claude" streams back."""
    cleanup: list[Callable[[], Awaitable[object]]] = []

    async def make(reply: Reply = quote_best_sentence, **changes: object) -> httpx2.AsyncClient:
        app = create_app(
            settings.model_copy(update=changes),
            embedder=HashingEmbedder(),
            claude=stub_client(reply),
        )
        lifespan = app.router.lifespan_context(app)
        await lifespan.__aenter__()
        cleanup.append(lambda: lifespan.__aexit__(None, None, None))
        client = httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app), base_url="http://test", timeout=30
        )
        cleanup.append(client.aclose)
        return client

    yield make
    for close in reversed(cleanup):
        await close()


@pytest.fixture
async def client(connect: Connect) -> httpx2.AsyncClient:
    return await connect()


@pytest.fixture(scope="session")
def samples() -> Path:
    return Path(__file__).parent.parent / "samples"
