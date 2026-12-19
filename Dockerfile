# syntax=docker/dockerfile:1

# ---- what the other stages start from --------------------------------------------------
# Pinned by digest: a tag can come to mean another image, a digest can't, so a build
# always starts from what was scanned. Dependabot updates both, for security fixes too.
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS python-base
FROM ghcr.io/astral-sh/uv:0.12.9@sha256:8b940d3a9d65bed080436972241af2e21c84b5e8c9193f7014ed71479ee795ff AS uv


# ---- builder: resolve and install dependencies with uv ---------------------------------
FROM python-base AS builder

COPY --from=uv /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Dependencies first, in their own layer: it's rebuilt only when the lockfile changes,
# not on every code change.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# Then our own package, installed as a normal (non-editable) wheel into the venv.
# README and LICENSE are part of the package metadata (pyproject.toml names both).
COPY README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

# The tokenizer's BPE file (for tokens-per-minute estimates), fetched now so a running
# gateway never downloads anything. The build fails if it can't be had.
ENV TIKTOKEN_CACHE_DIR=/app/.tiktoken
RUN /app/.venv/bin/python -c "from gateway.limits.tokens import load_encoding; assert load_encoding()"


# ---- runtime: what every final image shares --------------------------------------------
FROM python-base AS runtime

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY --from=builder --chown=app:app /app/.venv /app/.venv
USER app


# ---- mock: the fault-injecting provider (tests, demos, chaos runs only) ---------------
FROM runtime AS mock

COPY --chown=app:app mock_provider ./mock_provider
EXPOSE 9000
HEALTHCHECK --interval=5s --timeout=3s --start-period=5s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9000/healthz', timeout=2)"]
CMD ["uvicorn", "mock_provider.app:app", "--host", "0.0.0.0", "--port", "9000"]


# ---- gateway: the product. Last stage, so a plain `docker build .` builds this --------
FROM runtime AS gateway

ENV GATEWAY_SERVER__HOST=0.0.0.0 \
    GATEWAY_SERVER__PORT=8000 \
    TIKTOKEN_CACHE_DIR=/app/.tiktoken
COPY --from=builder --chown=app:app /app/.tiktoken /app/.tiktoken
# The routing and pricing configs, read at startup and on reload (GATEWAY_ROUTING_CONFIG
# and GATEWAY_PRICING_CONFIG override the paths; mount a directory over this one to change
# them without rebuilding the image).
COPY --chown=app:app config ./config
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=3s --start-period=5s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"]
CMD ["python", "-m", "gateway"]
