"""Fixed one-minute windows, counted in PostgreSQL so that all API processes share them.

They count per person and workspace, not per key: anyone may create more keys.
"""

from dataclasses import dataclass

from sqlalchemy import BigInteger, cast, delete, extract, func, select
from sqlalchemy.dialects.postgresql import insert

from citewell.db import Sessions
from citewell.models import RateWindow
from citewell.security import Principal

_WINDOW_S = 60


@dataclass(frozen=True, slots=True)
class Verdict:
    allowed: bool
    limit: int
    remaining: int
    retry_after_s: int


async def hit(sessions: Sessions, principal: Principal, bucket: str, limit: int) -> Verdict:
    """Count one request. The upsert is atomic, so parallel requests cannot slip through."""
    epoch = cast(func.floor(extract("epoch", func.clock_timestamp())), BigInteger)
    async with sessions.begin() as session:
        now = await session.scalar(select(epoch)) or 0
        window = now // _WINDOW_S
        statement = insert(RateWindow).values(
            workspace_id=principal.workspace_id,
            user_id=principal.user_id,
            bucket=bucket,
            window=window,
            hits=1,
        )
        hits = await session.scalar(
            statement.on_conflict_do_update(
                index_elements=["workspace_id", "user_id", "bucket", "window"],
                set_={"hits": RateWindow.hits + 1},
            ).returning(RateWindow.hits)
        )
        if hits == 1:
            await session.execute(
                delete(RateWindow).where(
                    RateWindow.workspace_id == principal.workspace_id,
                    RateWindow.user_id == principal.user_id,
                    RateWindow.window < window,
                )
            )
    used = hits or 1
    return Verdict(used <= limit, limit, max(limit - used, 0), _WINDOW_S - now % _WINDOW_S)
