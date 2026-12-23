# syntax=docker/dockerfile:1.7

# ---------- builder: resolve + install with uv from the lockfile ----------
FROM python:3.12-slim-bookworm AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3.12 \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# 1) dependencies only (cached layer; changes only when the lockfile changes)
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-install-project

# 2) the project itself, installed non-editable so the runtime needs only .venv
COPY . /app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

# ---------- runtime: slim, non-root ----------
FROM python:3.12-slim-bookworm AS runtime

RUN groupadd --system --gid 10001 radar \
 && useradd --system --uid 10001 --gid radar --home-dir /app --shell /usr/sbin/nologin radar \
 && mkdir -p /data \
 && chown radar:radar /data

WORKDIR /app
COPY --from=builder --chown=radar:radar /app/.venv /app/.venv
# frozen eval corpus: lets `radar kb load eval/corpus.jsonl` seed the KB offline
COPY --chown=radar:radar eval/ /app/eval/

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    RADAR_DB_PATH=/data/radar.db \
    RADAR_CHECKPOINT_PATH=/data/checkpoints.db

VOLUME ["/data"]
USER radar
EXPOSE 8000 8765

# Default healthcheck targets the web UI. It goes through MCP, so "healthy" means the
# whole stack answers. The mcp/seed services override it in docker-compose.yml.
HEALTHCHECK --interval=10s --timeout=5s --start-period=10s --retries=6 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/kb/stats', timeout=4)"]

ENTRYPOINT ["radar"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
