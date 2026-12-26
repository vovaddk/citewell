"""Hybrid search: full text and vectors, joined by reciprocal rank fusion, in one statement."""

import uuid
from dataclasses import dataclass
from typing import Any, Literal

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    CTE,
    ColumnElement,
    Float,
    cast,
    func,
    literal,
    literal_column,
    select,
    union_all,
)
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.ext.asyncio import AsyncSession

from citewell.access import can_read
from citewell.config import Settings
from citewell.embeddings import Vector
from citewell.models import EMBEDDING_DIM, Chunk, Document
from citewell.security import Principal
from citewell.textnorm import to_tsquery

type Mode = Literal["hybrid", "text", "vector"]

# Damps the difference between the first ranks. 60 is the value from the original RRF paper
# (Cormack et al., 2009); it was not tuned on the evaluation set.
RRF_K = 60


@dataclass(frozen=True, slots=True)
class Hit:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document: str
    heading_path: tuple[str, ...]
    page_start: int | None
    page_end: int | None
    text: str
    score: float


def _by_text(principal: Principal, tsquery: str, limit: int) -> CTE:
    query: Any = cast(tsquery, TSQUERY)
    # 1 = divide by 1 + log(length), so long passages do not win by size alone.
    score = func.ts_rank(Chunk.search, query, 1)
    best = (
        select(Chunk.id, score.label("score"))
        .join(Document, Document.id == Chunk.document_id)
        .where(can_read(principal), Chunk.search.op("@@")(query))
        .order_by(score.desc(), Chunk.id)
        .limit(limit)
        .subquery()
    )
    rank = func.row_number().over(order_by=(best.c.score.desc(), best.c.id))
    return select(best.c.id, rank.label("rank")).cte("by_text")


def _by_vector(principal: Principal, vector: Vector, model: str, limit: int) -> CTE:
    # Cosine distance, pgvector's <=> operator.
    query: Any = cast(vector, VECTOR(EMBEDDING_DIM))
    distance: ColumnElement[float] = Chunk.embedding.op("<=>", return_type=Float())(query)
    best = (
        select(Chunk.id, distance.label("distance"))
        .join(Document, Document.id == Chunk.document_id)
        .where(can_read(principal), Chunk.embedding_model == model)
        .order_by(distance, Chunk.id)
        .limit(limit)
        .subquery()
    )
    rank = func.row_number().over(order_by=(best.c.distance, best.c.id))
    return select(best.c.id, rank.label("rank")).cte("by_vector")


async def search(
    session: AsyncSession,
    principal: Principal,
    question: str,
    vector: Vector,
    embedding_model: str,
    settings: Settings,
    *,
    mode: Mode = "hybrid",
    top_k: int | None = None,
) -> list[Hit]:
    """Best passages among those the caller may read. The access rule is inside both branches."""
    # Rank fusion cannot see how weak a match is: a passage that shares one chance word with the
    # question would count as much as the closest vector. So next to vectors, text search only
    # proposes passages with every word, which suits codes and names. Alone, any word will do.
    tsquery = to_tsquery(question, every_word=mode == "hybrid")
    branches: list[CTE] = []
    if mode != "vector" and tsquery:
        branches.append(_by_text(principal, tsquery, settings.candidates))
    if mode != "text":
        branches.append(_by_vector(principal, vector, embedding_model, settings.candidates))
    if not branches:
        return []

    ranks = union_all(*(select(b.c.id, b.c.rank) for b in branches)).subquery()
    score = func.sum(literal(1.0, Float) / (literal_column(str(RRF_K)) + ranks.c.rank))
    fused = select(ranks.c.id, score.label("score")).group_by(ranks.c.id).cte("fused")
    rows = await session.execute(
        select(Chunk, Document.name, fused.c.score)
        .join(fused, fused.c.id == Chunk.id)
        .join(Document, Document.id == Chunk.document_id)
        .where(can_read(principal))
        .order_by(fused.c.score.desc(), Chunk.id)
        .limit(top_k or settings.top_k)
    )
    return [
        Hit(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            document=name,
            heading_path=tuple(chunk.heading_path),
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            text=chunk.text,
            score=float(score),
        )
        for chunk, name, score in rows
    ]
