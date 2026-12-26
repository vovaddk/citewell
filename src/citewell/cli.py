"""Command line: run the parts of the service and set it up."""

import argparse
import asyncio
import contextlib
import hashlib
import io
import signal
import sys
import tempfile
import urllib.request
from collections.abc import AsyncGenerator
from pathlib import Path

import uvicorn
from sqlalchemy import select

from citewell import accounts, documents
from citewell.config import Settings, get_settings
from citewell.db import Sessions, make_engine, make_sessions
from citewell.embeddings import make_embedder
from citewell.localdb import local_postgres
from citewell.migrate import upgrade
from citewell.models import Chunk, Document, IngestJob, JobStatus, Role
from citewell.observability import configure_logging
from citewell.worker import Worker

# Running answers get this long to end. Together with the final writes it stays below the ten
# seconds after which Docker kills a container.
_GRACE_S = 5
_MODEL_BASE = (
    "https://huggingface.co/intfloat/multilingual-e5-small/resolve/"
    "614241f622f53c4eeff9890bdc4f31cfecc418b3/onnx/"
)
# Local name, remote name, size, SHA-256
_MODEL_FILES = [
    (
        "model.onnx",
        "model_qint8_avx512_vnni.onnx",
        118_346_824,
        "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88",
    ),
    (
        "tokenizer.json",
        "tokenizer.json",
        17_082_730,
        "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    ),
]


@contextlib.asynccontextmanager
async def _database(settings: Settings) -> AsyncGenerator[Sessions]:
    engine = make_engine(settings)
    try:
        yield make_sessions(engine)
    finally:
        await engine.dispose()


async def migrate(settings: Settings) -> None:
    engine = make_engine(settings)
    try:
        await upgrade(engine)
    finally:
        await engine.dispose()
    print("The database schema is up to date.")


async def serve(settings: Settings, host: str, port: int) -> None:
    from citewell.api.app import create_app  # the other commands do not need the web stack

    config = uvicorn.Config(
        create_app(settings),
        host=host,
        port=port,
        log_config=None,
        server_header=False,
        timeout_graceful_shutdown=_GRACE_S,
    )
    await uvicorn.Server(config).serve()


async def worker(settings: Settings) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for name in ("SIGINT", "SIGTERM"):
        # Windows has no loop signal handlers. There Ctrl+C cancels, and the lease runs out.
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(getattr(signal, name), stop.set)
    async with _database(settings) as sessions:
        await Worker(sessions, make_embedder(settings), settings).run(stop)


async def create_workspace(settings: Settings, name: str, email: str) -> None:
    async with _database(settings) as sessions, sessions.begin() as session:
        key = await accounts.create_workspace(session, name, email)
    print(f"Workspace {name!r} is ready. This key is shown once:\n{key}")


async def reindex(settings: Settings) -> None:
    """Queue every document that has passages from another embedding model."""
    model = make_embedder(settings).name
    async with _database(settings) as sessions, sessions.begin() as session:
        stale = await session.scalars(
            select(Document).where(
                Document.id.in_(select(Chunk.document_id).where(Chunk.embedding_model != model))
            )
        )
        count = 0
        for document in stale:
            await documents.enqueue(session, document)
            count += 1
    print(f"Queued {count} documents for {model}.")


def download_model(settings: Settings, *, yes: bool) -> None:
    total = sum(size for _, _, size, _ in _MODEL_FILES) / 1e6
    print(
        f"intfloat/multilingual-e5-small, int8 ONNX, MIT licence, {total:.0f} MB\n"
        f"from huggingface.co to {settings.model_dir}"
    )
    if not yes and input("Download it? [y/N] ").strip().lower() != "y":
        sys.exit("Nothing was downloaded.")
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    for name, remote, size, sha256 in _MODEL_FILES:
        target = settings.model_dir / name
        if target.is_file() and _sha256(target) == sha256:
            print(f"{name}: already there")
            continue
        partial = target.with_suffix(".part")
        with (
            urllib.request.urlopen(_MODEL_BASE + remote, timeout=60) as response,  # noqa: S310
            partial.open("wb") as out,
        ):
            left = size
            while left > 0 and (block := response.read(min(left, 1 << 20))):
                out.write(block)
                left -= len(block)
        if _sha256(partial) != sha256:
            partial.unlink()
            sys.exit(f"{name}: the checksum is wrong, so the file was removed.")
        partial.replace(target)
        print(f"{name}: ok")


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _sample_files(folder: Path) -> dict[str, bytes]:
    files = sorted(p for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []
    if not files:
        sys.exit(f"No sample documents in {folder}. Run this from the repository root.")
    return {path.name: path.read_bytes() for path in files}


async def demo(host: str, port: int, files: dict[str, bytes]) -> None:
    """Everything in one process, on a throwaway database: no Docker, no model, no API key."""
    from citewell.api.app import create_app

    print("Starting a temporary PostgreSQL")
    with (
        tempfile.TemporaryDirectory(prefix="citewell-", ignore_cleanup_errors=True) as folder,
        local_postgres(Path(folder) / "db") as url,
    ):
        settings = Settings(database_url=url, embedder="hashing", answers="stub", log_json=False)
        await migrate(settings)
        embedder = make_embedder(settings)
        stop = asyncio.Event()
        async with _database(settings) as sessions:
            async with sessions.begin() as session:
                key = await accounts.create_workspace(session, "Demo", "admin@demo.example")
                principal = await accounts.authenticate(session, key)
                if principal is None:
                    raise RuntimeError("the new key does not work")
                viewer = await accounts.set_member(
                    session, principal, "viewer@demo.example", Role.VIEWER
                )
                viewer_key, _ = accounts.add_key(
                    session, principal.workspace_id, viewer, "demo", Role.VIEWER
                )
                for name, data in files.items():
                    await documents.store_upload(session, principal, name, data)
            work = Worker(sessions, embedder, settings)
            while await work.run_once():
                pass
            async with sessions() as session:
                failed = await session.scalars(
                    select(IngestJob.error).where(IngestJob.status != JobStatus.SUCCEEDED.value)
                )
                for error in failed:
                    print(f"Not indexed: {error}")
            print(
                f"\ncitewell demo, {len(files)} documents: http://{host}:{port}\n"
                f"  admin key   {key}\n"
                f"  viewer key  {viewer_key}\n"
                "Answers are quoted sentences: Claude is not called. Ctrl+C stops the demo.\n",
                flush=True,
            )
            background = asyncio.create_task(work.run(stop))
            config = uvicorn.Config(
                create_app(settings, embedder=embedder),
                host=host,
                port=port,
                log_config=None,
                timeout_graceful_shutdown=_GRACE_S,
            )
            try:
                await uvicorn.Server(config).serve()
            finally:
                stop.set()
                await background


def main() -> None:
    parser = argparse.ArgumentParser(prog="citewell", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="create or update the database schema")
    server = commands.add_parser("serve", help="run the API and the web page")
    commands.add_parser("worker", help="run one ingestion worker")
    workspace = commands.add_parser("create-workspace", help="add a workspace and its first admin")
    workspace.add_argument("name")
    workspace.add_argument("email")
    commands.add_parser("reindex", help="embed documents again after a change of the model")
    model = commands.add_parser("download-model", help="fetch the embedding model")
    model.add_argument("--yes", action="store_true", help="do not ask")
    local = commands.add_parser("demo", help="try everything locally with sample documents")
    local.add_argument("--samples", type=Path, default=Path("samples"))
    for command in (server, local):
        command.add_argument("--host", default="127.0.0.1")
        command.add_argument("--port", type=int, default=8093)
    args = parser.parse_args()

    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):  # a Windows console may not default to UTF-8
            stream.reconfigure(encoding="utf-8", errors="replace")
    settings = get_settings()
    configure_logging(as_json=settings.log_json and args.command != "demo")
    if args.command == "download-model":
        download_model(settings, yes=args.yes)
        return
    task = {
        "migrate": lambda: migrate(settings),
        "serve": lambda: serve(settings, args.host, args.port),
        "worker": lambda: worker(settings),
        "create-workspace": lambda: create_workspace(settings, args.name, args.email),
        "reindex": lambda: reindex(settings),
        "demo": lambda: demo(args.host, args.port, _sample_files(args.samples)),
    }[args.command]
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(task())


if __name__ == "__main__":
    main()
