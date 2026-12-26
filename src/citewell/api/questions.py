"""Search and answers."""

import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import asdict

import structlog
from fastapi import APIRouter, Depends
from fastapi.sse import EventSourceResponse, ServerSentEvent
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from citewell import audit, retrieval
from citewell.answering import CheckedCitation, Done, Record, Text
from citewell.api.deps import PrincipalDep, Services, ServicesDep, question_limit
from citewell.api.schemas import PassageOut, QuestionIn, SearchIn
from citewell.models import AnswerStatus, Chunk, Citation, Document, Question
from citewell.retrieval import Hit, Mode
from citewell.security import Principal

log = structlog.stdlib.get_logger()
router = APIRouter(prefix="/v1", tags=["questions"])


async def _find(
    services: Services, principal: Principal, query: str, mode: Mode = "hybrid", top_k: int = 0
) -> list[Hit]:
    vector = await asyncio.to_thread(services.embedder.embed_query, query)
    async with services.sessions() as session:
        return await retrieval.search(
            session,
            principal,
            query,
            vector,
            services.embedder.name,
            services.settings,
            mode=mode,
            top_k=top_k or None,
        )


@router.post("/search")
async def search(
    body: SearchIn, principal: PrincipalDep, services: ServicesDep
) -> list[PassageOut]:
    """Matching passages, without an answer and without any call to Claude."""
    hits = await _find(services, principal, body.query, body.mode, body.top_k)
    return [PassageOut.model_validate(asdict(hit)) for hit in hits]


@router.post(
    "/questions", response_class=EventSourceResponse, dependencies=[Depends(question_limit)]
)
async def ask(
    body: QuestionIn, principal: PrincipalDep, services: ServicesDep
) -> AsyncIterator[ServerSentEvent]:
    """Stream an answer: ``text`` and ``citation`` events, then one ``done``."""
    question_id = uuid.uuid4()
    record = Record()
    async with services.sessions.begin() as session:
        session.add(
            Question(
                id=question_id,
                workspace_id=principal.workspace_id,
                user_id=principal.user_id,
                question=body.question,
                status=AnswerStatus.RUNNING.value,
            )
        )
        audit.record(session, principal, "question.ask", question_id)
    saving: asyncio.Task[None] | None = None
    try:
        try:
            hits = await _find(services, principal, body.question)
            async for event in services.answerer.answer(principal, body.question, hits, record):
                match event:
                    case Text():
                        yield ServerSentEvent(data={"text": event.text}, event="text")
                    case CheckedCitation():
                        yield ServerSentEvent(data=asdict(event), event="citation")
                    case Done():
                        # Saved first: whoever sees "done" can rely on the record.
                        saving = _save_later(services, question_id, record)
                        await asyncio.shield(saving)
                        yield ServerSentEvent(data=_done(question_id, event, record), event="done")
        except Exception:
            log.exception("answer.failed", question_id=str(question_id))
            record.status, record.text = AnswerStatus.ERROR, ""
            record.citations.clear()
            done = Done(AnswerStatus.ERROR, discard_text=True, detail="Something went wrong.")
            yield ServerSentEvent(data=_done(question_id, done, record), event="done")
    finally:
        if saving is None:
            await asyncio.shield(_save_later(services, question_id, record))


def _done(question_id: uuid.UUID, done: Done, record: Record) -> dict[str, object]:
    return {
        "question_id": question_id,
        "status": done.status,
        "discard_text": done.discard_text,
        "detail": done.detail,
        "model": record.model,
        "input_tokens": sum(u.input_tokens for u in record.usage),
        "output_tokens": sum(u.output_tokens for u in record.usage),
        "cost_usd": None if record.cost is None else str(record.cost),
        "citations_rejected": record.rejected,
    }


def _save_later(services: Services, question_id: uuid.UUID, record: Record) -> asyncio.Task[None]:
    """Save in a task of its own: when the client leaves, the request is cancelled, this is not."""
    task = asyncio.create_task(_save(services, question_id, record))
    services.background.add(task)
    task.add_done_callback(services.background.discard)
    return task


async def _citations(
    session: AsyncSession, question_id: uuid.UUID, record: Record
) -> list[Citation]:
    """Rows for the citations. The document may have changed since they were checked.

    The quote of a passage that is gone stays, without a link. A deleted document takes its
    quotes with it. The locks keep both from happening between this look and the commit.
    """
    documents = set(
        await session.scalars(
            select(Document.id)
            .where(Document.id.in_({c.document_id for c in record.citations}))
            .order_by(Document.id)
            .with_for_update(read=True, key_share=True)
        )
    )
    chunks = set(
        await session.scalars(
            select(Chunk.id)
            .where(Chunk.id.in_({c.chunk_id for c in record.citations}))
            .order_by(Chunk.id)
            .with_for_update(read=True, key_share=True)
        )
    )
    return [
        Citation(
            question_id=question_id,
            number=c.number,
            chunk_id=c.chunk_id if c.chunk_id in chunks else None,
            document_id=c.document_id,
            start=c.start,
            end=c.end,
            quote=c.quote,
        )
        for c in record.citations
        if c.document_id in documents
    ]


async def close_abandoned(services: Services) -> int:
    """A process that was killed leaves questions "running". After a while they are errors."""
    async with services.sessions.begin() as session:
        closed = await session.scalars(
            update(Question)
            .where(
                Question.status == AnswerStatus.RUNNING.value,
                Question.created_at < func.now() - func.make_interval(0, 0, 0, 0, 0, 15),
            )
            .values(status=AnswerStatus.ERROR.value, detail="The service stopped meanwhile.")
            .returning(Question.id)
        )
        return len(closed.all())


async def _save(services: Services, question_id: uuid.UUID, record: Record) -> None:
    seconds = time.monotonic() - record.started
    async with services.sessions.begin() as session:
        await session.execute(
            update(Question)
            .where(Question.id == question_id)
            .values(
                status=record.status.value,
                detail=record.detail,
                answer=record.text,
                model=record.model,
                stop_reason=record.stop_reason,
                provider_request_id=record.request_id,
                input_tokens=sum(u.input_tokens for u in record.usage),
                output_tokens=sum(u.output_tokens for u in record.usage),
                cache_read_tokens=sum(u.cache_read_tokens for u in record.usage),
                cache_write_tokens=sum(u.cache_write_tokens for u in record.usage),
                cost_usd=record.cost,
                citations_rejected=record.rejected,
                latency_ms=round(seconds * 1000),
            )
        )
        if record.citations:
            session.add_all(await _citations(session, question_id, record))
    metrics = services.metrics
    metrics.answers.labels(record.status.value).inc()
    metrics.answer_seconds.observe(seconds)
    metrics.rejected.inc(record.rejected)
    metrics.cost.inc(float(record.cost or 0))
    for used in record.usage:
        metrics.tokens.labels(used.model, "input").inc(used.input_tokens)
        metrics.tokens.labels(used.model, "output").inc(used.output_tokens)
    log.info(
        "answer.done",
        question_id=str(question_id),
        status=record.status.value,
        model=record.model,
        citations=len(record.citations),
        rejected=record.rejected,
        ms=round(seconds * 1000),
    )
