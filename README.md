# ai-gateway

A resilient, OpenAI-compatible gateway that gives applications one stable API over multiple LLM providers, with automatic fallback, rate limits, budgets, caching and cost tracking.

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)

## Setup

```bash
uv sync
```

## Development

```bash
uv run pre-commit install     # run the checks on every commit
uv run ruff check .           # lint
uv run ruff format .          # format
uv run mypy src               # type-check (strict)
uv run pre-commit run -a      # everything, on all files
```
