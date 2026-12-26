"""Uploads, their status, sharing and passages."""

import uuid

from fastapi import APIRouter, HTTPException, Request, Response
from sqlalchemy import Row, delete, func, insert, select
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from citewell import audit
from citewell.access import can_read
from citewell.api.deps import EditorDep, PrincipalDep, SessionDep
from citewell.api.schemas import DocumentOut, DocumentPatch, OpenPassage, UploadOut
from citewell.documents import NameTaken, NotOwner, clean_name, enqueue, store_upload
from citewell.models import (
    Chunk,
    Document,
    DocumentGrant,
    IngestJob,
    JobStatus,
    Membership,
    Role,
    Visibility,
)
from citewell.parsing.base import ParseError
from citewell.security import Principal

router = APIRouter(prefix="/v1", tags=["documents"])


@router.put("/documents/{name}", status_code=202)
async def upload(
    name: str, request: Request, response: Response, principal: EditorDep, session: SessionDep
) -> UploadOut:
    """Upload the file as the raw request body. The same name again makes a new version."""
    # The size limit is enforced while reading, by the Guard middleware.
    data = await request.body()
    try:
        result = await store_upload(session, principal, clean_name(name), data)
    except ParseError as error:
        raise HTTPException(415, str(error)) from None
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    except NameTaken:
        raise HTTPException(409, "This name is not available. Choose another one.") from None
    except NotOwner:
        raise HTTPException(
            403, "This document is restricted: only its owner or an admin can replace it."
        ) from None
    if result.unchanged:
        response.status_code = 200
    return UploadOut(id=result.document_id, version=result.version, unchanged=result.unchanged)


@router.get("/documents")
async def list_documents(principal: PrincipalDep, session: SessionDep) -> list[DocumentOut]:
    return await _documents(session, principal)


@router.get("/documents/{document_id}")
async def get_document(
    document_id: uuid.UUID, principal: PrincipalDep, session: SessionDep
) -> DocumentOut:
    found = await _documents(session, principal, document_id)
    if not found:
        raise HTTPException(404, "No such document.")
    return found[0]


async def _documents(
    session: AsyncSession, principal: Principal, document_id: uuid.UUID | None = None
) -> list[DocumentOut]:
    newest = (
        select(IngestJob)
        .ext(distinct_on(IngestJob.document_id))
        .order_by(IngestJob.document_id, IngestJob.id.desc())
        .subquery()
    )
    job = aliased(IngestJob, newest)
    passages = (
        select(func.count()).where(Chunk.document_id == Document.id).correlate(Document)
    ).scalar_subquery()
    query = (
        select(Document, job, passages)
        .join(job, job.document_id == Document.id)
        .where(can_read(principal))
        .order_by(Document.name)
    )
    if document_id is not None:
        query = query.where(Document.id == document_id)
    return [_document_out(row, principal) for row in await session.execute(query)]


def _document_out(row: Row[Document, IngestJob, int], principal: Principal) -> DocumentOut:
    document, job, passages = row
    return DocumentOut(
        id=document.id,
        name=document.name,
        visibility=Visibility(document.visibility),
        mine=document.owner_id == principal.user_id,
        latest_version=document.latest_version,
        indexed_version=document.indexed_version,
        status=job.status,
        attempts=job.attempts,
        error=job.error,
        passages=passages,
        changes={"added": job.chunks_added, "kept": job.chunks_kept, "removed": job.chunks_removed},
        created_at=document.created_at,
    )


async def _owned(session: AsyncSession, principal: Principal, document_id: uuid.UUID) -> Document:
    """The document, if the caller may manage it: its owner or an admin."""
    document = await session.scalar(
        select(Document).where(Document.id == document_id, can_read(principal)).with_for_update()
    )
    if document is None:
        raise HTTPException(404, "No such document.")
    if document.owner_id != principal.user_id and not principal.has(Role.ADMIN):
        raise HTTPException(403, "Only the owner or an admin can do this.")
    return document


@router.patch("/documents/{document_id}", status_code=204)
async def share(
    document_id: uuid.UUID, body: DocumentPatch, principal: EditorDep, session: SessionDep
) -> None:
    """Set who can read the document. The list of readers replaces the earlier one."""
    document = await _owned(session, principal, document_id)
    readers = set(body.readers)
    members = set(
        await session.scalars(
            select(Membership.user_id).where(
                Membership.workspace_id == principal.workspace_id, Membership.user_id.in_(readers)
            )
        )
    )
    if members != readers:
        raise HTTPException(422, "Every reader must be a member of the workspace.")
    document.visibility = body.visibility.value
    await session.execute(delete(DocumentGrant).where(DocumentGrant.document_id == document.id))
    if readers:
        await session.execute(
            insert(DocumentGrant),
            [{"document_id": document.id, "user_id": reader} for reader in readers],
        )
    audit.record(
        session,
        principal,
        "document.share",
        document.id,
        visibility=body.visibility.value,
        readers=sorted(str(reader) for reader in readers),
    )


@router.post("/documents/{document_id}/retry", status_code=202)
async def retry(document_id: uuid.UUID, principal: EditorDep, session: SessionDep) -> None:
    """Queue a failed document again."""
    document = await _owned(session, principal, document_id)
    status = await session.scalar(
        select(IngestJob.status)
        .where(IngestJob.document_id == document.id)
        .order_by(IngestJob.id.desc())
        .limit(1)
    )
    if status != JobStatus.FAILED.value:
        raise HTTPException(409, "Only a failed document can be retried.")
    await enqueue(session, document)
    audit.record(session, principal, "document.retry", document.id)


@router.delete("/documents/{document_id}", status_code=204)
async def remove(document_id: uuid.UUID, principal: EditorDep, session: SessionDep) -> None:
    """Delete the document with its versions, passages and citations."""
    document = await _owned(session, principal, document_id)
    audit.record(session, principal, "document.delete", document.id, name=document.name)
    await session.delete(document)


@router.get("/passages/{chunk_id}")
async def open_passage(
    chunk_id: uuid.UUID, principal: PrincipalDep, session: SessionDep
) -> OpenPassage:
    """A passage with its neighbours, to read a citation in context."""
    row = (
        await session.execute(
            select(Chunk, Document.name)
            .join(Document, Document.id == Chunk.document_id)
            .where(Chunk.id == chunk_id, can_read(principal))
        )
    ).one_or_none()
    if row is None:
        raise HTTPException(404, "This passage no longer exists.")
    chunk, name = row
    around = await session.execute(
        select(Chunk.ordinal, Chunk.text).where(
            Chunk.document_id == chunk.document_id,
            Chunk.ordinal.in_([chunk.ordinal - 1, chunk.ordinal + 1]),
        )
    )
    neighbours = {ordinal: text for ordinal, text in around}
    return OpenPassage(
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        document=name,
        heading_path=chunk.heading_path,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        text=chunk.text,
        before=neighbours.get(chunk.ordinal - 1),
        after=neighbours.get(chunk.ordinal + 1),
    )
