"""Request dependencies: shared services, authentication, roles and rate limits."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from citewell import accounts, ratelimit
from citewell.answering import Answerer
from citewell.config import Settings
from citewell.db import Sessions
from citewell.embeddings import Embedder
from citewell.models import Role
from citewell.observability import Metrics
from citewell.security import KEY_PREFIX, Principal


@dataclass(slots=True)
class Services:
    settings: Settings
    sessions: Sessions
    embedder: Embedder
    answerer: Answerer
    metrics: Metrics
    # Final writes of answers whose client went away; awaited on shutdown.
    background: set[asyncio.Task[None]] = field(default_factory=set[asyncio.Task[None]])


def services(request: Request) -> Services:
    return request.app.state.services


ServicesDep = Annotated[Services, Depends(services)]


async def session(services: ServicesDep) -> AsyncIterator[AsyncSession]:
    """One transaction per request, committed before the response is sent."""
    async with services.sessions.begin() as session:
        yield session


SessionDep = Annotated[AsyncSession, Depends(session, scope="function")]

_bearer = HTTPBearer(auto_error=False, description="An API key that starts with cw_")


async def principal(
    services: ServicesDep,
    response: Response,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> Principal:
    found = None
    if credentials and credentials.credentials.startswith(KEY_PREFIX):
        async with services.sessions.begin() as session:
            found = await accounts.authenticate(session, credentials.credentials)
    if found is None:
        raise HTTPException(401, "A valid API key is required.", {"WWW-Authenticate": "Bearer"})
    limit = services.settings.requests_per_minute
    await _limit(services, found, "requests", limit, response)
    return found


async def _limit(
    services: Services, principal: Principal, bucket: str, limit: int, response: Response
) -> None:
    verdict = await ratelimit.hit(services.sessions, principal, bucket, limit)
    response.headers["X-RateLimit-Limit"] = str(verdict.limit)
    response.headers["X-RateLimit-Remaining"] = str(verdict.remaining)
    if not verdict.allowed:
        raise HTTPException(
            429,
            f"Limit of {limit} {bucket} per minute.",
            {"Retry-After": str(verdict.retry_after_s)},
        )


PrincipalDep = Annotated[Principal, Depends(principal)]


async def question_limit(
    services: ServicesDep, principal: PrincipalDep, response: Response
) -> None:
    limit = services.settings.questions_per_minute
    await _limit(services, principal, "questions", limit, response)


def needs(role: Role) -> Callable[[Principal], Awaitable[Principal]]:
    async def check(principal: PrincipalDep) -> Principal:
        if not principal.has(role):
            raise HTTPException(403, f"This needs the {role.value} role.")
        return principal

    return check


EditorDep = Annotated[Principal, Depends(needs(Role.EDITOR))]
AdminDep = Annotated[Principal, Depends(needs(Role.ADMIN))]
