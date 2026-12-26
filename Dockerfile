FROM ghcr.io/astral-sh/uv:0.13 AS uv

FROM python:3.13-slim AS build
COPY --from=uv /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --extra embeddings --no-install-project
COPY README.md LICENSE ./
COPY src src
RUN uv sync --locked --no-dev --extra embeddings --no-editable

FROM python:3.13-slim
RUN useradd --uid 10001 --create-home citewell
WORKDIR /app
COPY --from=build /app/.venv .venv
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1
USER citewell
EXPOSE 8093
CMD ["citewell", "serve", "--host", "0.0.0.0"]
