"""The ingestion queue: a table in PostgreSQL.

A claim is a lease. If a worker dies, its lease runs out and another worker takes the job.
Every write back is conditional on the lease token, so a worker that was only slow, not dead,
cannot overwrite the result of its successor. All times come from the database clock.
"""

import random
import uuid
from dataclasses import dataclass
from datetime import timedelta

from sqlalchemy import ColumnElement, and_, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from citewell.config import Settings
from citewell.models import IngestJob, JobStatus


@dataclass(frozen=True, slots=True)
class Lease:
    job_id: int
    document_id: uuid.UUID
    version: int
    attempt: int
    token: uuid.UUID


def _held(lease: Lease) -> ColumnElement[bool]:
    return and_(
        IngestJob.id == lease.job_id,
        IngestJob.lease_token == lease.token,
        IngestJob.status == JobStatus.RUNNING.value,
    )


async def claim(session: AsyncSession, settings: Settings) -> Lease | None:
    """Take the oldest job that is due. ``SKIP LOCKED`` keeps workers out of each other's way."""
    now = func.now()
    expired = and_(IngestJob.status == JobStatus.RUNNING.value, IngestJob.lease_expires_at < now)

    # A file that keeps killing workers must not be retried forever.
    await session.execute(
        update(IngestJob)
        .where(expired, IngestJob.attempts >= settings.job_max_attempts)
        .values(
            status=JobStatus.FAILED.value,
            error="The worker stopped while processing this file, on every attempt.",
            finished_at=now,
        )
    )
    job = await session.scalar(
        select(IngestJob)
        .where(
            or_(
                and_(IngestJob.status == JobStatus.QUEUED.value, IngestJob.run_after <= now),
                expired,
            )
        )
        .order_by(IngestJob.run_after, IngestJob.id)
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    if job is None:
        return None
    token = uuid.uuid4()
    lease = Lease(job.id, job.document_id, job.version, job.attempts + 1, token)
    await session.execute(
        update(IngestJob)
        .where(IngestJob.id == job.id)
        .values(
            status=JobStatus.RUNNING.value,
            attempts=lease.attempt,
            lease_token=token,
            lease_expires_at=now + timedelta(seconds=settings.job_lease_s),
        )
    )
    return lease


async def renew(session: AsyncSession, lease: Lease, settings: Settings) -> bool:
    """Extend the lease. False means it was lost."""
    result = await session.execute(
        update(IngestJob)
        .where(_held(lease))
        .values(lease_expires_at=func.now() + timedelta(seconds=settings.job_lease_s))
        .returning(IngestJob.id)
    )
    return result.first() is not None


async def finish(session: AsyncSession, lease: Lease, status: JobStatus, **values: object) -> bool:
    result = await session.execute(
        update(IngestJob)
        .where(_held(lease))
        .values(status=status.value, finished_at=func.now(), **values)
        .returning(IngestJob.id)
    )
    return result.first() is not None


async def fail(
    session: AsyncSession, lease: Lease, error: str, settings: Settings, *, permanent: bool
) -> JobStatus | None:
    """Give up, or put the job back with a growing, jittered delay. None: the lease was lost."""
    if permanent or lease.attempt >= settings.job_max_attempts:
        done = await finish(session, lease, JobStatus.FAILED, error=error)
        return JobStatus.FAILED if done else None
    delay = settings.job_backoff_s * 2 ** (lease.attempt - 1) * random.uniform(0.8, 1.2)  # noqa: S311
    result = await session.execute(
        update(IngestJob)
        .where(_held(lease))
        .values(
            status=JobStatus.QUEUED.value,
            error=error,
            run_after=func.now() + timedelta(seconds=delay),
        )
        .returning(IngestJob.id)
    )
    return JobStatus.QUEUED if result.first() is not None else None
