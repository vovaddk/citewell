"""Uploads, versions, the queue and what happens when a worker dies."""

import asyncio
import subprocess
import sys
import uuid
from collections.abc import Sequence
from datetime import timedelta

from sqlalchemy import func, select, update

from citewell import queue
from citewell.config import Settings
from citewell.db import Sessions
from citewell.documents import enqueue, store_upload
from citewell.embeddings import HashingEmbedder, Vector
from citewell.models import Chunk, Document, DocumentVersion, IngestJob, JobStatus
from citewell.worker import Worker
from conftest import Ingest, Space

DOC = "# Guide\n\n## One\n\nFirst text.\n\n## Two\n\nSecond text.\n\n## Three\n\nThird text.\n"


async def chunks(sessions: Sessions, document_id: uuid.UUID) -> dict[str, uuid.UUID]:
    async with sessions() as session:
        rows = await session.execute(
            select(Chunk.text, Chunk.id)
            .where(Chunk.document_id == document_id)
            .order_by(Chunk.ordinal)
        )
        return {text: chunk_id for text, chunk_id in rows}


async def jobs(sessions: Sessions) -> list[IngestJob]:
    async with sessions() as session:
        return list(await session.scalars(select(IngestJob).order_by(IngestJob.id)))


async def test_an_edit_replaces_only_the_changed_passage(
    sessions: Sessions, space: Space, ingest: Ingest
) -> None:
    document = await ingest(space.editor.principal, "guide.md", DOC)
    before = await chunks(sessions, document)

    async with sessions.begin() as session:
        same = await store_upload(session, space.editor.principal, "guide.md", DOC.encode())
    assert same.unchanged
    assert same.version == 1

    edited = "# Guide\n\n## Zero\n\nNew text.\n\n" + DOC.removeprefix("# Guide\n\n")
    await ingest(space.editor.principal, "guide.md", edited.replace("Second", "Changed"))
    after = await chunks(sessions, document)
    assert list(after) == ["New text.", "First text.", "Changed text.", "Third text."]
    assert after["First text."] == before["First text."]
    assert after["Third text."] == before["Third text."]
    last = (await jobs(sessions))[-1]
    assert (last.chunks_added, last.chunks_kept, last.chunks_removed) == (2, 2, 1)
    async with sessions() as session:
        stored = select(DocumentVersion.version).where(DocumentVersion.content.is_not(None))
        assert list(await session.scalars(stored)) == [2]


async def test_a_repeated_passage_is_kept_as_often_as_it_occurs(
    sessions: Sessions, space: Space, ingest: Ingest
) -> None:
    same = "# A\n\nThe same text.\n\n"
    document = await ingest(space.editor.principal, "a.md", same)
    async with sessions() as session:
        count = select(func.count()).where(Chunk.document_id == document)
        assert await session.scalar(count) == 1
    await ingest(space.editor.principal, "a.md", (same + "# B\n\nOther.\n\n") * 3)
    async with sessions() as session:
        assert await session.scalar(count) == 6
    assert [j.status for j in await jobs(sessions)] == [JobStatus.SUCCEEDED] * 2


async def test_concurrent_uploads_of_one_name_end_with_the_newest(
    sessions: Sessions, space: Space, settings: Settings
) -> None:
    async def upload(number: int) -> int:
        async with sessions.begin() as session:
            data = f"# T\n\nText number {number}.".encode()
            return (await store_upload(session, space.editor.principal, "race.md", data)).version

    workers = [Worker(sessions, HashingEmbedder(), settings) for _ in range(3)]
    stop = asyncio.Event()
    running = [asyncio.create_task(w.run(stop)) for w in workers]
    versions = await asyncio.gather(*(upload(n) for n in range(8)))
    assert sorted(versions) == list(range(1, 9))
    async with asyncio.timeout(60):
        while any(j.status in {"queued", "running"} for j in await jobs(sessions)):  # noqa: ASYNC110
            await asyncio.sleep(0.05)
    stop.set()
    await asyncio.gather(*running)

    async with sessions() as session:
        document = (await session.scalars(select(Document))).one()
        texts = list(await session.scalars(select(Chunk.text)))
    assert document.indexed_version == document.latest_version == 8
    assert texts == [f"Text number {versions.index(8)}."]
    assert {j.status for j in await jobs(sessions)} <= {"succeeded", "superseded"}
    assert (await jobs(sessions))[-1].status == "succeeded"


_SLOW_WORKER = """
import asyncio, sys, time
from citewell.config import Settings
from citewell.db import make_engine, make_sessions
from citewell.embeddings import HashingEmbedder
from citewell.worker import Worker

class Slow(HashingEmbedder):
    def embed_passages(self, texts):
        print("embedding", flush=True)
        time.sleep(60)

settings = Settings(database_url=sys.argv[1], job_lease_s=2)
asyncio.run(Worker(make_sessions(make_engine(settings)), Slow(), settings).run_once())
"""


async def test_a_killed_worker_leaves_the_job_to_the_next_one(
    sessions: Sessions, space: Space, settings: Settings, worker: Worker
) -> None:
    async with sessions.begin() as session:
        upload = await store_upload(session, space.editor.principal, "guide.md", DOC.encode())
    process = subprocess.Popen(  # noqa: ASYNC220 - starts at once
        [sys.executable, "-c", _SLOW_WORKER, settings.database_url],
        stdout=subprocess.PIPE,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        assert process.stdout
        line = await asyncio.to_thread(process.stdout.readline)
        assert line.strip() == "embedding"
    finally:
        process.kill()
        await asyncio.to_thread(process.wait)

    assert await chunks(sessions, upload.document_id) == {}
    assert not await worker.run_once()  # the lease of the dead worker still holds
    async with asyncio.timeout(20):
        while not await worker.run_once():  # noqa: ASYNC110 - the state is in the database
            await asyncio.sleep(0.1)
    (job,) = await jobs(sessions)
    assert (job.status, job.attempts) == ("succeeded", 2)
    assert len(await chunks(sessions, upload.document_id)) == 3


async def test_a_worker_that_lost_its_lease_cannot_write(
    sessions: Sessions, space: Space, settings: Settings
) -> None:
    async with sessions.begin() as session:
        upload = await store_upload(session, space.editor.principal, "guide.md", DOC.encode())
        document_id = upload.document_id

    class Overtaken(HashingEmbedder):
        """While it embeds, another worker takes the job over."""

        def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
            asyncio.run_coroutine_threadsafe(expire(), loop).result(10)
            return super().embed_passages(texts)

    async def expire() -> None:
        async with sessions.begin() as session:
            past = func.now() - timedelta(seconds=1)
            await session.execute(update(IngestJob).values(lease_expires_at=past))
        async with sessions.begin() as session:
            assert await queue.claim(session, settings)

    loop = asyncio.get_running_loop()
    assert await Worker(sessions, Overtaken(), settings).run_once()
    assert await chunks(sessions, document_id) == {}  # the whole swap was rolled back
    (job,) = await jobs(sessions)
    assert (job.status, job.attempts) == ("running", 2)


async def test_the_heartbeat_keeps_a_slow_job(
    sessions: Sessions, space: Space, settings: Settings
) -> None:
    short = settings.model_copy(update={"job_lease_s": 0.6})

    class Slow(HashingEmbedder):
        def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
            import time

            time.sleep(1.5)
            return super().embed_passages(texts)

    async with sessions.begin() as session:
        await store_upload(session, space.editor.principal, "guide.md", DOC.encode())
    slow = asyncio.create_task(Worker(sessions, Slow(), short).run_once())
    await asyncio.sleep(1.2)
    assert not await Worker(sessions, HashingEmbedder(), short).run_once()
    await slow
    (job,) = await jobs(sessions)
    assert (job.status, job.attempts) == ("succeeded", 1)


async def test_errors_are_retried_and_then_reported(
    sessions: Sessions, space: Space, settings: Settings
) -> None:
    class Broken(HashingEmbedder):
        def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
            raise RuntimeError("password=hunter2")

    async with sessions.begin() as session:
        await store_upload(session, space.editor.principal, "guide.md", DOC.encode())
    broken = Worker(sessions, Broken(), settings)
    while await broken.run_once():
        pass
    (job,) = await jobs(sessions)
    assert (job.status, job.attempts) == ("failed", settings.job_max_attempts)
    assert job.error == "Internal error (RuntimeError)."


async def test_an_unreadable_file_fails_at_once_and_the_old_version_stays(
    sessions: Sessions, space: Space, worker: Worker, ingest: Ingest
) -> None:
    document = await ingest(space.editor.principal, "guide.md", DOC)
    async with sessions.begin() as session:
        await store_upload(session, space.editor.principal, "guide.md", b"\xff\xfe broken")
    assert await worker.run_once()
    assert not await worker.run_once()
    last = (await jobs(sessions))[-1]
    assert (last.status, last.attempts) == ("failed", 1)
    assert last.error == "The file is not UTF-8 text."
    assert len(await chunks(sessions, document)) == 3


async def test_a_file_that_kills_every_worker_is_given_up(
    sessions: Sessions, space: Space, settings: Settings, worker: Worker
) -> None:
    async with sessions.begin() as session:
        await store_upload(session, space.editor.principal, "guide.md", DOC.encode())
    for _ in range(settings.job_max_attempts):
        async with sessions.begin() as session:
            assert await queue.claim(session, settings)
        async with sessions.begin() as session:
            past = func.now() - timedelta(seconds=1)
            await session.execute(update(IngestJob).values(lease_expires_at=past))
    assert not await worker.run_once()
    (job,) = await jobs(sessions)
    assert job.status == "failed"
    assert job.error
    assert "on every attempt" in job.error


async def test_another_embedding_model_replaces_all_vectors(
    sessions: Sessions, space: Space, settings: Settings, ingest: Ingest
) -> None:
    document_id = await ingest(space.editor.principal, "guide.md", DOC)

    class Other(HashingEmbedder):
        name = "other-model"

    async with sessions.begin() as session:
        await enqueue(session, await session.get_one(Document, document_id))
    assert await Worker(sessions, Other(), settings).run_once()
    async with sessions() as session:
        models = list(await session.scalars(select(Chunk.embedding_model)))
    assert models == ["other-model"] * 3


async def test_a_document_deleted_during_the_work_stays_deleted(
    sessions: Sessions, space: Space, settings: Settings
) -> None:
    async with sessions.begin() as session:
        upload = await store_upload(session, space.editor.principal, "guide.md", DOC.encode())

    class Deleting(HashingEmbedder):
        def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
            asyncio.run_coroutine_threadsafe(remove(), loop).result(10)
            return super().embed_passages(texts)

    async def remove() -> None:
        async with sessions.begin() as session:
            await session.delete(await session.get_one(Document, upload.document_id))

    loop = asyncio.get_running_loop()
    assert await Worker(sessions, Deleting(), settings).run_once()
    assert await chunks(sessions, upload.document_id) == {}
    assert await jobs(sessions) == []
