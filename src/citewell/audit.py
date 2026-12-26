"""Audit trail. Events join the caller's transaction: action and record commit together."""

from sqlalchemy.ext.asyncio import AsyncSession

from citewell.models import AuditEvent
from citewell.security import Principal


def record(
    session: AsyncSession,
    principal: Principal,
    action: str,
    target: object = None,
    **detail: object,
) -> None:
    session.add(
        AuditEvent(
            workspace_id=principal.workspace_id,
            actor_id=principal.user_id,
            key_id=principal.key_id,
            action=action,
            target=None if target is None else str(target),
            detail=detail,
        )
    )
