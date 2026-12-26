"""Storing uploads and queueing them for the worker, in one transaction."""

import hashlib
import re
import unicodedata
import uuid
from dataclasses import dataclass

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from citewell import audit
from citewell.access import can_read
from citewell.models import Document, DocumentVersion, IngestJob, JobStatus, Role, Visibility
from citewell.parsing.sniff import sniff
from citewell.security import Principal


class NameTaken(Exception):
    """The name belongs to a document the caller may not read."""


class NotOwner(Exception):
    """A restricted document is replaced by its owner or an admin only."""


@dataclass(frozen=True, slots=True)
class Upload:
    document_id: uuid.UUID
    version: int
    unchanged: bool


def clean_name(name: str) -> str:
    """A display name, never a path: the bytes live in the database."""
    name = unicodedata.normalize("NFC", name).strip()
    # Bidirectional controls could make "exe.pdf" look like something else.
    if (
        not name
        or len(name) > 200
        or re.search(r"[/\\\x00-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2066-\u2069]", name)
    ):
        raise ValueError("A document name has 1 to 200 characters and no slashes.")
    return name


async def store_upload(
    session: AsyncSession, principal: Principal, name: str, data: bytes
) -> Upload:
    """Add a version of ``name`` and queue it. The caller commits.

    The upsert locks the document row, so concurrent uploads of one name get version numbers
    one after another. A file identical to the newest version changes nothing.
    """
    kind = sniff(name, data)
    sha256 = hashlib.sha256(data).hexdigest()
    statement = insert(Document).values(
        id=uuid.uuid4(),
        workspace_id=principal.workspace_id,
        name=name,
        owner_id=principal.user_id,
        visibility=Visibility.WORKSPACE.value,
        latest_version=0,
        indexed_version=0,
    )
    document_id = await session.scalar(
        statement.on_conflict_do_update(
            index_elements=["workspace_id", "name"], set_={"name": statement.excluded.name}
        ).returning(Document.id)
    )
    document = await session.scalar(
        select(Document)
        .where(Document.id == document_id, can_read(principal))
        .execution_options(populate_existing=True)
    )
    if document is None:
        raise NameTaken
    if (
        document.visibility == Visibility.RESTRICTED.value
        and document.owner_id != principal.user_id
        and not principal.has(Role.ADMIN)
    ):
        raise NotOwner

    if document.latest_version:
        latest = await session.execute(
            select(DocumentVersion.sha256, IngestJob.status)
            .join(
                IngestJob,
                (IngestJob.document_id == DocumentVersion.document_id)
                & (IngestJob.version == DocumentVersion.version),
            )
            .where(
                DocumentVersion.document_id == document.id,
                DocumentVersion.version == document.latest_version,
            )
            .order_by(IngestJob.id.desc())
            .limit(1)
        )
        row = latest.one_or_none()
        if row and row.sha256 == sha256 and row.status != JobStatus.FAILED.value:
            return Upload(document.id, document.latest_version, unchanged=True)

    document.latest_version += 1
    session.add(
        DocumentVersion(
            document_id=document.id,
            version=document.latest_version,
            kind=kind,
            sha256=sha256,
            size=len(data),
            content=data,
            uploaded_by=principal.user_id,
        )
    )
    await enqueue(session, document)
    audit.record(
        session,
        principal,
        "document.upload",
        document.id,
        name=name,
        version=document.latest_version,
        sha256=sha256,
    )
    return Upload(document.id, document.latest_version, unchanged=False)


async def enqueue(session: AsyncSession, document: Document) -> None:
    """Queue the newest version and retire queued jobs for older ones."""
    await session.execute(
        update(IngestJob)
        .where(IngestJob.document_id == document.id, IngestJob.status == JobStatus.QUEUED.value)
        .values(status=JobStatus.SUPERSEDED.value)
    )
    session.add(
        IngestJob(
            document_id=document.id,
            version=document.latest_version,
            status=JobStatus.QUEUED.value,
        )
    )
    await session.flush()
