"""Members, API keys, usage and the audit trail."""

import uuid
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import func, select

from citewell import accounts, audit
from citewell.api.deps import AdminDep, PrincipalDep, ServicesDep, SessionDep
from citewell.api.schemas import (
    AuditOut,
    KeyIn,
    KeyOut,
    Me,
    MemberIn,
    MemberOut,
    NewKeyOut,
    UsageOut,
)
from citewell.models import ApiKey, AuditEvent, Membership, Question, Role, User, Workspace

_MAX_KEYS = 20
router = APIRouter(prefix="/v1", tags=["workspace"])


@router.get("/me")
async def me(principal: PrincipalDep, session: SessionDep, services: ServicesDep) -> Me:
    workspace = await session.get_one(Workspace, principal.workspace_id)
    user = await session.get_one(User, principal.user_id)
    return Me(
        workspace=workspace.name,
        user_id=user.id,
        email=user.email,
        role=principal.role,
        answers=services.settings.answers,
        embedder=services.embedder.name,
    )


@router.get("/members")
async def list_members(principal: AdminDep, session: SessionDep) -> list[MemberOut]:
    rows = await session.execute(
        select(Membership.user_id, User.email, Membership.role)
        .join(User, User.id == Membership.user_id)
        .where(Membership.workspace_id == principal.workspace_id)
        .order_by(User.email)
    )
    return [MemberOut.model_validate(row) for row in rows]


@router.post("/members")
async def set_member(body: MemberIn, principal: AdminDep, session: SessionDep) -> MemberOut:
    try:
        user_id = await accounts.set_member(session, principal, body.email, body.role)
    except accounts.LastAdmin:
        raise HTTPException(409, "A workspace needs at least one admin.") from None
    return MemberOut(user_id=user_id, email=body.email.lower(), role=body.role)


@router.delete("/members/{user_id}", status_code=204)
async def remove_member(user_id: uuid.UUID, principal: AdminDep, session: SessionDep) -> None:
    try:
        removed = await accounts.remove_member(session, principal, user_id)
    except accounts.LastAdmin:
        raise HTTPException(409, "A workspace needs at least one admin.") from None
    if not removed:
        raise HTTPException(404, "No such member.")


@router.get("/keys")
async def list_keys(principal: PrincipalDep, session: SessionDep) -> list[KeyOut]:
    """The caller's own keys in this workspace."""
    keys = await session.scalars(
        select(ApiKey)
        .where(ApiKey.workspace_id == principal.workspace_id, ApiKey.user_id == principal.user_id)
        .order_by(ApiKey.created_at)
    )
    return [KeyOut.model_validate(key) for key in keys]


@router.post("/keys", status_code=201)
async def create_key(
    body: KeyIn,
    principal: PrincipalDep,
    session: SessionDep,
    member: Annotated[uuid.UUID | None, Query(description="Admins only: another member.")] = None,
) -> NewKeyOut:
    """Create a key that can do no more than the key used to create it."""
    if body.role.level > principal.role.level:
        raise HTTPException(403, "A key cannot have a higher role than yours.")
    owner = member or principal.user_id
    if owner != principal.user_id:
        if not principal.has(Role.ADMIN):
            raise HTTPException(403, "Only an admin can create keys for others.")
        if await session.get(Membership, (principal.workspace_id, owner)) is None:
            raise HTTPException(404, "No such member.")
    active = await session.scalar(
        select(func.count()).where(
            ApiKey.workspace_id == principal.workspace_id,
            ApiKey.user_id == owner,
            ApiKey.revoked_at.is_(None),
        )
    )
    if (active or 0) >= _MAX_KEYS:
        raise HTTPException(409, f"{_MAX_KEYS} active keys are the limit. Revoke one first.")
    key, row = accounts.add_key(session, principal.workspace_id, owner, body.name, body.role)
    audit.record(session, principal, "key.create", row.id, role=body.role.value, owner=str(owner))
    await session.flush()
    await session.refresh(row)
    return NewKeyOut(**KeyOut.model_validate(row).model_dump(), key=key)


@router.delete("/keys/{key_id}", status_code=204)
async def revoke_key(key_id: uuid.UUID, principal: PrincipalDep, session: SessionDep) -> None:
    row = await session.scalar(
        select(ApiKey).where(
            ApiKey.id == key_id,
            ApiKey.workspace_id == principal.workspace_id,
            ApiKey.revoked_at.is_(None),
        )
    )
    if row is None or (row.user_id != principal.user_id and not principal.has(Role.ADMIN)):
        raise HTTPException(404, "No such key.")
    if Role(row.role).level > principal.role.level:
        raise HTTPException(403, "A key cannot revoke one with a higher role.")
    row.revoked_at = func.now()
    audit.record(session, principal, "key.revoke", key_id)


@router.get("/usage")
async def usage(principal: AdminDep, session: SessionDep) -> UsageOut:
    """Totals of the last 30 days."""
    rows = await session.execute(
        select(
            Question.status,
            func.count(),
            func.sum(Question.input_tokens),
            func.sum(Question.output_tokens),
            func.coalesce(func.sum(Question.cost_usd), 0),
            func.count().filter(Question.cost_usd.is_(None)),
        )
        .where(
            Question.workspace_id == principal.workspace_id,
            Question.created_at > func.now() - func.make_interval(0, 0, 0, 30),
        )
        .group_by(Question.status)
    )
    result = UsageOut(
        questions=0,
        by_status={},
        input_tokens=0,
        output_tokens=0,
        cost_usd=Decimal(0),
        unknown_cost=0,
    )
    for status, count, tokens_in, tokens_out, cost, unknown in rows:
        result.questions += count
        result.by_status[status] = count
        result.input_tokens += tokens_in
        result.output_tokens += tokens_out
        result.cost_usd += cost
        result.unknown_cost += unknown
    return result


@router.get("/audit")
async def list_audit(
    principal: AdminDep,
    session: SessionDep,
    before: Annotated[int | None, Query(description="Return events older than this id.")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[AuditOut]:
    query = select(AuditEvent).where(AuditEvent.workspace_id == principal.workspace_id)
    if before is not None:
        query = query.where(AuditEvent.id < before)
    events = await session.scalars(query.order_by(AuditEvent.id.desc()).limit(limit))
    return [AuditOut.model_validate(event) for event in events]
