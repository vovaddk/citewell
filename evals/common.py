"""Shared by the evaluations: the question set, and a workspace filled through the real worker."""

import contextlib
import json
import tempfile
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select

from citewell import accounts
from citewell.config import Settings
from citewell.db import Sessions, make_engine, make_sessions
from citewell.documents import store_upload
from citewell.embeddings import Embedder, make_embedder
from citewell.localdb import local_postgres
from citewell.migrate import upgrade
from citewell.models import Chunk, Document
from citewell.security import Principal
from citewell.worker import Worker

ROOT = Path(__file__).parent.parent


@dataclass(frozen=True, slots=True)
class Evidence:
    document: str
    text: str


@dataclass(frozen=True, slots=True)
class Case:
    id: int
    kind: str
    language: str
    question: str
    evidence: tuple[Evidence, ...]  # empty: the documents do not answer the question
    expect: tuple[str, ...]  # patterns a correct answer matches


@dataclass(frozen=True, slots=True)
class Corpus:
    sessions: Sessions
    principal: Principal
    embedder: Embedder
    settings: Settings
    passages: int


def load_cases() -> list[Case]:
    rows = json.loads((ROOT / "evals" / "questions.json").read_text(encoding="utf-8"))
    return [
        Case(
            row["id"],
            row["kind"],
            row["language"],
            row["question"],
            tuple(Evidence(**item) for item in row["evidence"]),
            tuple(row["expect"]),
        )
        for row in rows
    ]


@contextlib.asynccontextmanager
async def corpus(settings: Settings) -> AsyncGenerator[Corpus]:
    """A temporary database with all samples indexed."""
    with (
        tempfile.TemporaryDirectory(prefix="citewell-", ignore_cleanup_errors=True) as folder,
        local_postgres(Path(folder) / "db") as url,
    ):
        settings = settings.model_copy(update={"database_url": url})
        embedder = make_embedder(settings)
        engine = make_engine(settings)
        try:
            await upgrade(engine)
            sessions = make_sessions(engine)
            async with sessions.begin() as session:
                key = await accounts.create_workspace(session, "eval", "eval@example.com")
                principal = await accounts.authenticate(session, key)
                if principal is None:
                    raise RuntimeError("the new key does not work")
                for path in sorted((ROOT / "samples").iterdir()):
                    await store_upload(session, principal, path.name, path.read_bytes())
            worker = Worker(sessions, embedder, settings)
            while await worker.run_once():
                pass
            passages = await _check_labels(sessions)
            yield Corpus(sessions, principal, embedder, settings, passages)
        finally:
            await engine.dispose()


async def _check_labels(sessions: Sessions) -> int:
    """Every label must point to exactly one passage, or the numbers would mean nothing."""
    async with sessions() as session:
        rows = await session.execute(
            select(Document.name, Chunk.text).join(Chunk, Chunk.document_id == Document.id)
        )
        passages = [(name, text) for name, text in rows]
    for case in load_cases():
        for evidence in case.evidence:
            found = sum(n == evidence.document and evidence.text in t for n, t in passages)
            if found != 1:
                raise ValueError(f"question {case.id}: evidence is in {found} passages, not in 1")
    return len(passages)
