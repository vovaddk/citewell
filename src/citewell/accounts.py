"""Workspaces, members and API keys."""

import uuid

from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from citewell import audit
from citewell.models import ApiKey, Document, DocumentGrant, Membership, Role, User, Workspace
from citewell.security import Principal, hash_key, new_key


class LastAdmin(Exception):
    """The change would leave the workspace without an admin."""


async def authenticate(session: AsyncSession, key: str) -> Principal | None:
    """Resolve a key. The role is the lower of the key's and the member's current role."""
    row = (
        await session.execute(
            select(ApiKey, Membership.role)
            .join(
                Membership,
                (Membership.workspace_id == ApiKey.workspace_id)
                & (Membership.user_id == ApiKey.user_id),
            )
            .where(ApiKey.key_hash == hash_key(key), ApiKey.revoked_at.is_(None))
        )
    ).one_or_none()
    if row is None:
        return None
    api_key, member_role = row
    # Once a minute is precise enough and saves a write on most requests.
    await session.execute(
        update(ApiKey)
        .where(
            ApiKey.id == api_key.id,
            func.coalesce(ApiKey.last_used_at, func.to_timestamp(0))
            < func.now() - func.make_interval(0, 0, 0, 0, 0, 1),
        )
        .values(last_used_at=func.now())
    )
    role = min(Role(api_key.role), Role(member_role), key=lambda r: r.level)
    return Principal(api_key.id, api_key.user_id, api_key.workspace_id, role)


async def create_workspace(session: AsyncSession, name: str, admin_email: str) -> str:
    """Create a workspace with its first admin. Returns the admin's key."""
    workspace = Workspace(id=uuid.uuid4(), name=name)
    session.add(workspace)
    await session.flush()
    user_id = await _user(session, admin_email)
    session.add(Membership(workspace_id=workspace.id, user_id=user_id, role=Role.ADMIN.value))
    await session.flush()
    key, api_key = add_key(session, workspace.id, user_id, "first key", Role.ADMIN)
    await session.flush()
    principal = Principal(api_key.id, user_id, workspace.id, Role.ADMIN)
    audit.record(session, principal, "workspace.create", workspace.id, name=name)
    return key


async def _user(session: AsyncSession, email: str) -> uuid.UUID:
    email = email.strip().lower()
    await session.execute(
        insert(User).values(id=uuid.uuid4(), email=email).on_conflict_do_nothing()
    )
    return (await session.scalars(select(User.id).where(User.email == email))).one()


def add_key(
    session: AsyncSession, workspace_id: uuid.UUID, user_id: uuid.UUID, name: str, role: Role
) -> tuple[str, ApiKey]:
    key, prefix, key_hash = new_key()
    row = ApiKey(
        id=uuid.uuid4(),
        workspace_id=workspace_id,
        user_id=user_id,
        name=name,
        prefix=prefix,
        key_hash=key_hash,
        role=role.value,
    )
    session.add(row)
    return key, row


async def set_member(
    session: AsyncSession, principal: Principal, email: str, role: Role
) -> uuid.UUID:
    """Add a member or change a role."""
    user_id = await _user(session, email)
    if role is not Role.ADMIN:
        await _keep_an_admin(session, principal.workspace_id, user_id)
    statement = insert(Membership).values(
        workspace_id=principal.workspace_id, user_id=user_id, role=role.value
    )
    await session.execute(
        statement.on_conflict_do_update(
            index_elements=["workspace_id", "user_id"], set_={"role": statement.excluded.role}
        )
    )
    audit.record(session, principal, "member.set", user_id, role=role.value)
    return user_id


async def remove_member(session: AsyncSession, principal: Principal, user_id: uuid.UUID) -> bool:
    """Remove a member, their keys and the documents shared with them in this workspace."""
    await _keep_an_admin(session, principal.workspace_id, user_id)
    membership = await session.get(Membership, (principal.workspace_id, user_id))
    if membership is None:
        return False
    await session.delete(membership)
    await session.execute(
        update(ApiKey)
        .where(
            ApiKey.workspace_id == principal.workspace_id,
            ApiKey.user_id == user_id,
            ApiKey.revoked_at.is_(None),
        )
        .values(revoked_at=func.now())
    )
    await session.execute(
        delete(DocumentGrant).where(
            DocumentGrant.user_id == user_id,
            DocumentGrant.document_id.in_(
                select(Document.id).where(Document.workspace_id == principal.workspace_id)
            ),
        )
    )
    audit.record(session, principal, "member.remove", user_id)
    return True


async def _keep_an_admin(
    session: AsyncSession, workspace_id: uuid.UUID, user_id: uuid.UUID
) -> None:
    # Locking the workspace row stops two admins from demoting each other at the same moment.
    await session.execute(
        select(Workspace.id).where(Workspace.id == workspace_id).with_for_update()
    )
    admins = set(
        await session.scalars(
            select(Membership.user_id).where(
                Membership.workspace_id == workspace_id, Membership.role == Role.ADMIN.value
            )
        )
    )
    if admins == {user_id}:
        raise LastAdmin
