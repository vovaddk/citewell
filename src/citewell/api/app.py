"""Application factory."""

import asyncio
import mimetypes
import secrets
from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from anthropic import AsyncAnthropic
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CollectorRegistry
from prometheus_client.core import Metric
from prometheus_client.exposition import CONTENT_TYPE_LATEST, generate_latest
from prometheus_client.registry import Collector
from sqlalchemy import text

from citewell import __version__
from citewell.answering import Answerer
from citewell.api import documents, questions, workspace
from citewell.api.deps import Services
from citewell.api.middleware import Guard
from citewell.config import Settings, get_settings
from citewell.db import make_engine, make_sessions
from citewell.embeddings import Embedder, make_embedder
from citewell.observability import Metrics, configure_logging, queue_gauge
from citewell.stub import stub_client

log = structlog.stdlib.get_logger()
_WEB = Path(__file__).parent.parent / "web"
# On Windows the type comes from the registry, where .js is sometimes text/plain. With
# "nosniff" the browser would then refuse to run it.
mimetypes.add_type("text/javascript", ".js")


def _claude(settings: Settings) -> AsyncAnthropic:
    if settings.answers == "stub":
        return stub_client()
    # Credentials come from the environment, the way the SDK documents it.
    return AsyncAnthropic(timeout=settings.answer_timeout_s)


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    claude: AsyncAnthropic | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        engine = make_engine(settings)
        sessions = make_sessions(engine)
        answerer = Answerer(claude or _claude(settings), sessions, settings)
        state = Services(settings, sessions, embedder or make_embedder(settings), answerer, metrics)
        app.state.services = state
        sweeper = asyncio.create_task(_sweep(state))
        yield
        sweeper.cancel()
        if state.background:
            await asyncio.wait(state.background, timeout=3)
        await engine.dispose()

    app = FastAPI(
        title="citewell", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None
    )
    app.add_middleware(Guard, metrics=metrics, max_upload_bytes=settings.max_upload_bytes)
    app.include_router(workspace.router)
    app.include_router(documents.router)
    app.include_router(questions.router)

    @app.get("/healthz", tags=["operations"])
    async def healthz() -> dict[str, str]:
        """The process is up."""
        return {"status": "ok", "version": __version__}

    @app.get("/readyz", tags=["operations"])
    async def readyz(request: Request) -> dict[str, str]:
        """The database answers and has the schema."""
        services: Services = request.app.state.services
        try:
            async with services.sessions() as session:
                await session.execute(text("SELECT 1 FROM alembic_version"))
        except Exception:
            raise HTTPException(503, "The database is not ready.") from None
        return {"status": "ready"}

    @app.get("/metrics", tags=["operations"])
    async def get_metrics(request: Request) -> Response:
        token = settings.metrics_token
        if token is not None and token.get_secret_value():
            sent = request.headers.get("authorization", "")
            if not secrets.compare_digest(
                sent.encode(), f"Bearer {token.get_secret_value()}".encode()
            ):
                raise HTTPException(401, "A metrics token is required.")
        services: Services = request.app.state.services
        jobs = CollectorRegistry()
        gauge = await queue_gauge(services.sessions)
        jobs.register(_Once(gauge))
        return Response(
            generate_latest(metrics.registry) + generate_latest(jobs),
            media_type=CONTENT_TYPE_LATEST,
        )

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(_WEB / "index.html")

    app.mount("/static", StaticFiles(directory=_WEB), name="static")
    return app


async def _sweep(services: Services) -> None:
    while True:
        try:
            if closed := await questions.close_abandoned(services):
                log.warning("answer.abandoned", count=closed)
        except Exception:
            log.exception("answer.sweep_error")
        await asyncio.sleep(300)


class _Once(Collector):
    """Collector for a gauge that was already read."""

    def __init__(self, gauge: Metric) -> None:
        self._gauge = gauge

    def collect(self) -> Iterable[Metric]:
        return [self._gauge]


def app() -> FastAPI:
    """Entry point for ``uvicorn --factory citewell.api.app:app``."""
    settings = get_settings()
    configure_logging(as_json=settings.log_json)
    return create_app(settings)
