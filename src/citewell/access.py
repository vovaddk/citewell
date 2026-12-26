"""The one place that decides which documents a caller may read.

Every query that touches documents or chunks puts this condition in its WHERE clause, so rows
the caller may not see never leave PostgreSQL. The membership is looked up in the same
statement: removing a member takes effect on their next query.
"""

from sqlalchemy import ColumnElement, and_, exists, or_, select, true

from citewell.models import Document, DocumentGrant, Membership, Role, Visibility
from citewell.security import Principal


def can_read(principal: Principal) -> ColumnElement[bool]:
    member = and_(
        Membership.workspace_id == Document.workspace_id,
        Membership.user_id == principal.user_id,
    )
    granted = exists(
        select(true()).where(
            DocumentGrant.document_id == Document.id,
            DocumentGrant.user_id == principal.user_id,
        )
    )
    allowed = [
        Document.visibility == Visibility.WORKSPACE.value,
        Document.owner_id == principal.user_id,
        granted,
    ]
    if principal.has(Role.ADMIN):  # the key's own limit; the membership row is checked below
        allowed.append(Membership.role == Role.ADMIN.value)
    return and_(
        Document.workspace_id == principal.workspace_id,
        exists(select(true()).select_from(Membership).where(member, or_(*allowed))),
    )
