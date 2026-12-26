"""Structured logs and metrics. Neither ever contains a question, a document text or a key."""

import logging
import re
import sys

import structlog
from prometheus_client import CollectorRegistry, Counter, Histogram
from prometheus_client.core import GaugeMetricFamily
from sqlalchemy import func, select

from citewell.db import Sessions
from citewell.models import IngestJob

# PostgreSQL and asyncpg quote the offending value in some messages.
_VALUES = re.compile(
    r"(DETAIL:|invalid input for query argument \$\d+:).*?"
    r"(?=\n\[SQL|\n\s*\n|\nTraceback|\nHINT|\Z)",
    re.DOTALL,
)


def hide_values(
    _logger: object, _method: str, event: structlog.typing.EventDict
) -> structlog.typing.EventDict:
    if isinstance(error := event.get("exception"), str):
        event["exception"] = _VALUES.sub(r"\1 (hidden)", error)
    return event


def configure_logging(*, as_json: bool) -> None:
    shared: list[structlog.typing.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.format_exc_info,
        hide_values,
    ]
    renderer = (
        structlog.processors.JSONRenderer(ensure_ascii=False)
        if as_json
        else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[*shared, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(foreign_pre_chain=shared, processor=renderer)
    )
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.INFO)
    for noisy in ("httpx2", "alembic.runtime.migration", "pixeltable_pgserver"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").disabled = True  # replaced by the request log below


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "citewell_http_requests",
            "HTTP requests",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "citewell_http_request_seconds",
            "Time to the end of the response",
            ["route"],
            registry=self.registry,
        )
        self.answers = Counter(
            "citewell_answers", "Questions by outcome", ["status"], registry=self.registry
        )
        self.answer_seconds = Histogram(
            "citewell_answer_seconds",
            "Time to the full answer",
            buckets=(0.5, 1, 2, 5, 10, 20, 40, 80, 160),
            registry=self.registry,
        )
        self.tokens = Counter(
            "citewell_tokens", "Tokens used", ["model", "kind"], registry=self.registry
        )
        self.cost = Counter("citewell_cost_usd", "Known cost in USD", registry=self.registry)
        self.rejected = Counter(
            "citewell_citations_rejected", "Citations that failed the check", registry=self.registry
        )


async def queue_gauge(sessions: Sessions) -> GaugeMetricFamily:
    """Read from the database at scrape time, so the worker needs no metrics port of its own."""
    gauge = GaugeMetricFamily("citewell_ingest_jobs", "Ingestion jobs by status", labels=["status"])
    async with sessions() as session:
        rows = await session.execute(
            select(IngestJob.status, func.count()).group_by(IngestJob.status)
        )
        for status, count in rows:
            gauge.add_metric([status], count)
    return gauge
