# ai-gateway

A resilient, OpenAI-compatible gateway that gives applications one stable API over multiple LLM providers, with automatic fallback, rate limits, budgets, caching and cost tracking.

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)

## Setup

```bash
uv sync
cp .env.example .env    # optional: every setting has a default
```

## Run

```bash
uv run python -m gateway                 # host and port from settings (default 127.0.0.1:8000)
curl http://127.0.0.1:8000/healthz       # {"status":"ok"}
```

Interactive API docs are at `/docs` (disabled when `GATEWAY_ENV=prod`).

### Mock provider

`mock_provider/` is a fake, OpenAI-compatible LLM provider used by the tests. It needs no API key and its replies are deterministic.

```bash
uv run uvicorn mock_provider.app:app --port 9000
curl http://127.0.0.1:9000/v1/chat/completions -H "content-type: application/json"   -d '{"model": "mock-small", "messages": [{"role": "user", "content": "hi"}]}'
```

## Development

```bash
uv run pre-commit install     # run the checks on every commit
uv run ruff check .           # lint
uv run ruff format .          # format
uv run mypy src mock_provider # type-check (strict)
uv run pytest                 # tests with coverage (gate: 85%)
uv run pre-commit run -a      # everything, on all files
```
