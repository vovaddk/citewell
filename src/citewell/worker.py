"""Background worker: parse, chunk, embed, and swap the document's passages in one transaction."""

import asyncio
import contextlib
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass

import structlog
from sqlalchemy import delete, insert, select, update

from citewell import queue
from citewell.chunking import Passage
from citewell.config import Settings
from citewell.db import Sessions
from citewell.embeddings import Embedder, Vector
from citewell.models import Chunk, Document, DocumentVersion, JobStatus
from citewell.parsing import sandbox
from citewell.parsing.base import ParseError
from citewell.textnorm import to_tsvector

log = structlog.stdlib.get_logger()


class LeaseLost(Exception):
    """Another worker owns the job now. Its result counts, ours is dropped."""


@dataclass(frozen=True, slots=True)
class Changes:
    added: int
    kept: int
    removed: int


def _embed_text(passage: Passage) -> str:
    return "\n".join((*passage.heading_path, passage.text))


class Worker:
    def __init__(self, sessions: Sessions, embedder: Embedder, settings: Settings) -> None:
        self._sessions = sessions
        self._embedder = embedder
        self._settings = settings

    async def run(self, stop: asyncio.Event) -> None:
        log.info("worker.started", embedder=self._embedder.name)
        while not stop.is_set():
            try:
                worked = await self.run_once()
            except Exception:
                # The database may be restarting. The job keeps its lease and comes back later.
                log.exception("worker.loop_error")
                worked = False
            if not worked:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), self._settings.worker_poll_s)
        log.info("worker.stopped")

    async def run_once(self) -> bool:
        """Process one job. False when the queue has nothing due."""
        async with self._sessions.begin() as session:
            lease = await queue.claim(session, self._settings)
        if lease is None:
            return False
        bound = log.bind(
            job_id=lease.job_id, document_id=str(lease.document_id), attempt=lease.attempt
        )
        work = asyncio.create_task(self._process(lease))
        heartbeat = asyncio.create_task(self._heartbeat(lease, work))
        try:
            changes = await work
        except ParseError as error:
            await self._fail(lease, str(error), permanent=True)
            bound.warning("ingest.rejected", reason=str(error))
        except (LeaseLost, asyncio.CancelledError):
            task = asyncio.current_task()
            if task and task.cancelling():  # shutdown, not a lost lease
                raise
            bound.warning("ingest.lease_lost")
        except Exception as error:
            # The text of an unexpected error can hold SQL or paths, so users see only its type.
            await self._fail(lease, f"Internal error ({type(error).__name__}).", permanent=False)
            bound.exception("ingest.error")
        else:
            if changes is None:
                bound.info("ingest.superseded")
            else:
                bound.info(
                    "ingest.done",
                    added=changes.added,
                    kept=changes.kept,
                    removed=changes.removed,
                )
        finally:
            heartbeat.cancel()
            work.cancel()
        return True

    async def _heartbeat(self, lease: queue.Lease, work: asyncio.Task[Changes | None]) -> None:
        while True:
            await asyncio.sleep(self._settings.job_lease_s / 3)
            try:
                async with self._sessions.begin() as session:
                    held = await queue.renew(session, lease, self._settings)
            except Exception:
                log.exception("ingest.heartbeat_error", job_id=lease.job_id)
                continue
            if not held:
                work.cancel()
                return

    async def _fail(self, lease: queue.Lease, message: str, *, permanent: bool) -> None:
        async with self._sessions.begin() as session:
            await queue.fail(session, lease, message, self._settings, permanent=permanent)

    async def _process(self, lease: queue.Lease) -> Changes | None:
        model = self._embedder.name
        async with self._sessions() as session:
            version = (
                await session.execute(
                    select(DocumentVersion.kind, DocumentVersion.content).where(
                        DocumentVersion.document_id == lease.document_id,
                        DocumentVersion.version == lease.version,
                    )
                )
            ).one_or_none()
            known = Counter(
                await session.scalars(
                    select(Chunk.content_hash).where(
                        Chunk.document_id == lease.document_id, Chunk.embedding_model == model
                    )
                )
            )
        if version is None or version.content is None:
            return await self._supersede(lease)

        passages = await asyncio.to_thread(
            sandbox.parse, version.kind, version.content, self._settings
        )
        if not passages:
            raise ParseError("The file contains no readable text.")
        if len(passages) > self._settings.max_chunks:
            raise ParseError(f"The document has more than {self._settings.max_chunks:,} passages.")

        # The slow part, outside any transaction and only for passages that are new.
        wanted = Counter(p.content_hash for p in passages)
        fresh = {
            p.content_hash: p
            for p in passages
            if wanted[p.content_hash] > known[p.content_hash]  # the same text can occur twice
        }
        vectors: dict[str, Vector] = {}
        if fresh:
            embedded = await asyncio.to_thread(
                self._embedder.embed_passages, [_embed_text(p) for p in fresh.values()]
            )
            vectors = dict(zip(fresh, embedded, strict=True))
        return await self._swap(lease, passages, vectors)

    async def _supersede(self, lease: queue.Lease) -> None:
        async with self._sessions.begin() as session:
            await queue.finish(session, lease, JobStatus.SUPERSEDED)

    async def _swap(
        self, lease: queue.Lease, passages: list[Passage], vectors: dict[str, Vector]
    ) -> Changes | None:
        """Replace the passages. Readers see the old document or the new one, never a mix."""
        model = self._embedder.name
        async with self._sessions.begin() as session:
            document = await session.scalar(
                select(Document).where(Document.id == lease.document_id).with_for_update()
            )
            if document is None:
                return None  # deleted meanwhile; its jobs went with it
            if lease.version < document.latest_version:
                await queue.finish(session, lease, JobStatus.SUPERSEDED)
                return None

            old: defaultdict[str, list[uuid.UUID]] = defaultdict(list)
            rows = await session.execute(
                select(Chunk.id, Chunk.content_hash, Chunk.embedding_model)
                .where(Chunk.document_id == document.id)
                .order_by(Chunk.ordinal.desc())
            )
            leftovers: list[uuid.UUID] = []
            for row in rows:
                if row.embedding_model == model:
                    old[row.content_hash].append(row.id)
                else:
                    leftovers.append(row.id)

            added: list[dict[str, object]] = []
            kept: list[dict[str, object]] = []
            for ordinal, passage in enumerate(passages):
                place: dict[str, object] = {
                    "ordinal": ordinal,
                    "page_start": passage.page_start,
                    "page_end": passage.page_end,
                }
                if old[passage.content_hash]:
                    # Same id, so citations made earlier still open this passage.
                    kept.append({"id": old[passage.content_hash].pop(), **place})
                    continue
                if passage.content_hash not in vectors:
                    # It was there when we looked and is gone now. Start over with a fresh view.
                    raise RuntimeError("the document changed while it was processed")
                added.append(
                    {
                        "id": uuid.uuid4(),
                        "document_id": document.id,
                        "heading_path": list(passage.heading_path),
                        "text": passage.text,
                        "content_hash": passage.content_hash,
                        "search": to_tsvector(" ".join(passage.heading_path), passage.text),
                        "embedding": vectors[passage.content_hash],
                        "embedding_model": model,
                        **place,
                    }
                )
            leftovers += [chunk_id for ids in old.values() for chunk_id in ids]
            if leftovers:
                await session.execute(delete(Chunk).where(Chunk.id.in_(leftovers)))
            if kept:
                await session.execute(update(Chunk), kept)
            if added:
                await session.execute(insert(Chunk), added)
            document.indexed_version = lease.version
            await session.execute(
                update(DocumentVersion)
                .where(
                    DocumentVersion.document_id == document.id,
                    DocumentVersion.version < lease.version,
                )
                .values(content=None)
            )
            changes = Changes(len(added), len(kept), len(leftovers))
            if not await queue.finish(
                session,
                lease,
                JobStatus.SUCCEEDED,
                error=None,
                chunks_added=changes.added,
                chunks_kept=changes.kept,
                chunks_removed=changes.removed,
            ):
                raise LeaseLost  # rolls the whole swap back
        return changes
