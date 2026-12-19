# LLM Reliability Gateway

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
curl http://127.0.0.1:8000/readyz        # {"status":"ready","checks":{"postgres":"ok","redis":"ok"}}
```

`/healthz` is liveness: it only says the process is up, so an orchestrator never restarts a gateway because Redis is down. `/readyz` is readiness: it pings PostgreSQL and Redis concurrently (each within `GATEWAY_READINESS__TIMEOUT_S`) and returns 503 naming the dependency that failed, so a load balancer stops sending traffic until it recovers. Neither needs an API key, and neither is ever shed under load.

Interactive API docs are at `/docs` (disabled when `GATEWAY_ENV=prod`).

### A chat completion through the gateway

The `model` field is an alias (`fast`, `smart`) that [config/routing.yaml](config/routing.yaml) maps to provider candidates. The shipped config uses only the mock provider, so start it first (see [Mock provider](#mock-provider)):

```bash
uv run uvicorn mock_provider.app:app --port 9000      # terminal 1
uv run python -m gateway                              # terminal 2 (GATEWAY_MOCK__BASE_URL defaults to :9000)
curl http://127.0.0.1:8000/v1/chat/completions -H "content-type: application/json" \
  -H "Authorization: Bearer $GATEWAY_API_KEY" \
  -d '{"model": "fast", "messages": [{"role": "user", "content": "hello"}]}'
```

Any OpenAI SDK works too: point its `base_url` at `http://127.0.0.1:8000/v1` and pass the gateway key as its `api_key`.

### Authentication

Every `/v1` route needs a gateway API key, sent as `Authorization: Bearer <key>`; `/healthz` doesn't. Keys look like `gw_<env>_<prefix>_<secret>` and work only in the environment they were issued for. The gateway stores only an HMAC of each key, keyed with `GATEWAY_AUTH__KEY_PEPPER` (required in prod; changing it invalidates every key). Keys live in PostgreSQL, so the gateway needs the database running.

A missing, unknown or wrong key gets `401 invalid_api_key` with `WWW-Authenticate: Bearer`, and the OpenAI SDKs raise `AuthenticationError` without retrying. Only the holder of a valid secret is told that it is revoked or expired. Key rows are cached in memory for `GATEWAY_AUTH__CACHE_TTL_S` (30 s), which is also how long a revocation can take to reach a running gateway.

Each key has scopes. Its alias list says which models it may call (`*` for all, including aliases added later). A new key starts with none, so least privilege is the default. `GET /v1/models` lists only the key's aliases. Calling or retrieving any other alias gets `403 alias_not_allowed`, even if that alias doesn't exist, so a key learns nothing outside its scope. A separate admin flag opens the management endpoints and grants no aliases by itself. Changes to a key's scopes, like revocations, reach a running gateway within the cache TTL.

### Issuing keys

The `gateway` command (installed with the package, and present in the image) manages tenants and keys directly in the database. No HTTP endpoint manages them. Run it with the same `GATEWAY_ENV`, `GATEWAY_DATABASE__DSN` and `GATEWAY_AUTH__KEY_PEPPER` as the gateway the keys are for.

```bash
gateway tenants create acme
gateway keys create --tenant acme --name web-app --alias fast --alias smart   # or --all-aliases; --admin; --expires-in-days 90; --rpm 120
gateway keys list [--tenant acme]
gateway keys revoke 3f9a1c0b7d2e
docker compose exec gateway gateway keys list                                   # the same, inside compose
```

`keys create` prints the new key to stdout, once. Only its HMAC is stored, so a lost key can't be recovered, only replaced. Messages go to stderr, so `KEY=$(gateway keys create ...)` captures just the key. A key must be granted something (an alias, `--all-aliases` or `--admin`). Every create and revoke is written to the `audit_log` table in the same transaction, with the acting user (`--actor`, by default `cli:<your user name>`).

### Budgets

A budget caps what a tenant (all its keys together) or one key may spend, in USD, per UTC day (resetting at 00:00 UTC) or calendar month:

```bash
gateway budgets set --tenant acme --period monthly --limit-usd 500                    # the whole tenant
gateway budgets set --tenant acme --key 3f9a1c0b7d2e --period daily --limit-usd 25    # one key
gateway budgets list --tenant acme
gateway budgets remove --tenant acme --period monthly
```

Each tenant, and each key, has at most one budget per period; `set` again changes the limit. A request counts against every budget that covers it, its key's and its tenant's. Limits are exact to a billionth of a dollar (stored as `NUMERIC(18, 9)`). Budgets are loaded with the key and cached with it, so a change applies within `GATEWAY_AUTH__CACHE_TTL_S`. Every change is in the `audit_log`, with the previous limit. A key or tenant with no budget is unlimited.

Budgets are enforced before the call, so concurrent requests can't spend past a cap together. Each request first reserves its worst case: its whole prompt at the input price plus its `max_tokens` (`GATEWAY_LIMITS__MAX_OUTPUT_TOKENS`, 16,384, if it sets none) at the output price, at the dearest model its alias may fall back to. The reservation must fit, alongside what is already spent and what other requests in flight have reserved, within every budget that covers the request; otherwise the answer is `429 budget_exceeded`, saying how much is left. It is not retryable, and nothing is sent upstream. After the call, the reservation is settled to the real cost (the `X-Cost-USD` one). A failed call costs nothing, and a stream cut short costs its estimated usage. A lower `max_tokens` lowers the worst case, so a request close to the cap can still fit.

How far a budget can overshoot, exactly: at every moment, spent + reserved ≤ cap + the sum of overruns, where an overrun is what a request's real cost exceeded its estimate by. Since the estimate is a worst case, an overrun needs the tokenizer to undercount the prompt (another provider's tokenizer, or the character fallback) or a provider to exceed `max_tokens`. Without one, the cap is exact. Past the cap, nothing more is admitted until the period ends. `tests/redis/test_budget_invariants.py` checks this with Hypothesis: concurrent requests from several instances with random costs, some crashing mid-call, and an observer snapshotting every counter throughout. A ledger that checks before reserving, in two Redis calls instead of one script, fails the same test.

The counters live in Redis, updated by Lua scripts, so every instance shares them and two instances can never both take the last dollar. They count in nano-dollars, as integers, so they stay exact. A request is counted in the period it started in, even if it ends after midnight. Budgets **fail closed**: while Redis can't be reached, a request on a budget gets `503 budget_unavailable` rather than spending unchecked (keys without a budget are served as usual). A model with no price can't be capped, so a request on a budget whose alias can reach one gets `403 model_not_priced`. A request whose gateway crashed before settling can't hold its reservation for long: once the request's deadline plus `GATEWAY_BUDGETS__RESERVATION_MARGIN_S` (60 s) has passed, no live request can settle it, and a reaper releases it and logs `budget_reservation_reaped` with its request id. Every instance runs a reaper, every `GATEWAY_BUDGETS__REAPER_INTERVAL_S` (10 s), but a lock in Redis (`SET NX PX`) lets only one reap at a time. A request that does settle after being reaped is still charged what it cost. `GATEWAY_BUDGETS__ENABLED=false` turns enforcement off.

### Rate limits

Each key may make a number of chat requests per minute: its own `--rpm`, or `GATEWAY_RATE_LIMIT__DEFAULT_RPM` (600) if it has none. A key can send its whole minute's allowance at once, then refills evenly (a token bucket). Past that, the answer is `429 rate_limited` with `Retry-After` in seconds, before anything is sent upstream. The OpenAI SDKs wait and retry on their own.

Each key also has tokens per minute, `GATEWAY_RATE_LIMIT__DEFAULT_TPM` (200,000). Before the call, a request reserves its prompt (counted with tiktoken's `o200k_base`, or a character estimate if the tokenizer can't be loaded) plus its `max_tokens` (`GATEWAY_RATE_LIMIT__REPLY_TOKENS`, 1024, if it sets none). After the call, the reservation is settled to the provider's own count: unused tokens go back, an overrun is charged too, and a failed call gives everything back. Over time a key is charged exactly what it used. `GATEWAY_RATE_LIMIT__TPM_ENABLED=false` turns the token limit off on its own.

Every chat response, the 429s included, says where the key stands: `X-RateLimit-Limit`, `X-RateLimit-Remaining` and `X-RateLimit-Reset` (whole seconds until the bucket is full) for requests, and the same with `-Tokens` on the end for tokens. A 429 also carries `Retry-After`, so a client knows when to retry rather than guessing.

The buckets live in Redis and are updated by one Lua script, so every gateway instance shares them and two instances can never both take the last request. Time comes from Redis's clock, not the instances', so their clock skew doesn't matter. If Redis can't be reached, each instance limits on its own, in memory, at a stricter `GATEWAY_RATE_LIMIT__LOCAL_SHARE` (a quarter) of every limit: the gateway keeps serving, without knowing what the other instances admitted. A circuit breaker stops it waiting on a dead Redis; it logs `redis_degraded` and `redis_breaker_open`, tries Redis again every `GATEWAY_RATE_LIMIT__REDIS_RETRY_S` (5 s), and logs `redis_recovered` when it's back. `GATEWAY_RATE_LIMIT__ENABLED=false` turns rate limiting off.

With `"stream": true` the answer comes as Server-Sent Events (`text/event-stream`), chunk by chunk, ending with `data: [DONE]`, as OpenAI sends it. Usage is included only when you ask with `stream_options: {"include_usage": true}`. If the provider fails before the first chunk, you get a normal JSON error with the right status. If it fails mid-stream, you get a final `data: {"error": ...}` event and no `[DONE]` (the OpenAI SDKs raise on it). If your client disconnects, the gateway stops reading from the provider. Behind nginx, the gateway's `X-Accel-Buffering: no` header stops nginx from buffering the stream.

The routing config is validated at startup: an unknown provider, a typo'd key or inconsistent timeouts stop the gateway with every problem listed. Set `GATEWAY_ROUTING_CONFIG` to use another file. An unknown alias gets `404 model_not_found`. Routes and prices can be changed without a restart: see [Changing the config](#changing-the-config).

Prices live in `config/pricing.yaml` (`GATEWAY_PRICING_CONFIG`), in USD per million tokens for input, output and cached input. Each model keeps its whole price history, each entry with an `effective_from`, and a request is priced at the entry in force when it was made, so a price change never alters what earlier requests cost: add a new entry, never edit an old one. Prices are exact decimals, read from the file's text without passing through a binary float. A broken price table stops startup; a routed model with no price is logged as `price_missing`.

The config's `models` section declares what each provider model can do (`streaming`, `tools`, `json_mode`, `vision`) and its `context_window`, and every candidate must have an entry. A request is only routed to models that can serve it. Tools, JSON mode or images need the matching capability, and the request (estimated at about 4 characters per token, plus `max_tokens`) must fit the window. If no model behind the alias qualifies, the answer is `400 no_capable_candidate`, naming what was missing.

`GET /v1/models` lists the aliases in OpenAI's format (so `client.models.list()` works), and `GET /v1/models/{alias}` describes one. Only aliases are listed, never the provider models behind them.

Every response carries `X-Request-Id`. Responses that called a provider also say how they were served:

| Header | Meaning |
| --- | --- |
| `X-Gateway-Provider` | The provider of the last attempt, e.g. `mock` |
| `X-Gateway-Model` | The provider model of the last attempt |
| `X-Attempts` | Upstream calls made for this request |
| `X-Fallback-Used` | `true` if a provider other than the first one was tried |
| `X-Cost-USD` | What the request cost, e.g. `0.0000021` (non-streamed answers; see below) |
| `X-Cache` | `HIT`, `MISS`, `COALESCED` or `BYPASS`: what the response cache did (see below) |

Cost is the provider's token counts at the price in force when the request arrived, for the model that answered: uncached input, cached input (at its discounted price) and output. It is computed exactly, in decimal, and rounded once to a billionth of a dollar (half to even). A non-streamed answer has it in `X-Cost-USD` and in `usage.cost_usd`, as a decimal string so no client reads it as a lossy float. A stream's headers leave before its usage exists, so its cost is in the final usage chunk (with `stream_options.include_usage`) and in the access log. A stream cut short is costed on an estimate, and the log says so (`usage_estimated: true`). A model with no price is served but not costed: no header, no field. Cached prompt tokens are reported as `usage.prompt_tokens_details.cached_tokens`, as OpenAI does. Anthropic's cache writes are priced as plain input, so their cost is slightly understated.

Answers can be served from a response cache in Redis, streamed or not: plain and streamed requests share entries, and a hit for a streaming client is replayed as a stream of the same shape, ending in `[DONE]`. Which aliases are cached, and for how long, is set per alias under `cache` in the routing config (`ttl_s`; `allow_tools: true` also caches requests that offer tools). `GATEWAY_CACHE__ENABLED=false` turns the cache off everywhere. A request is eligible when its alias is cached, it has `temperature: 0` (or sends `X-Cache-Opt-In: true` to accept a reused sampled answer) and it offers no tools unless the alias allows them. `Cache-Control: no-cache` or `no-store` skips the cache for one request. The key is a SHA-256 of the tenant, the alias with the routing config version and the models behind it, the messages, the sampling parameters, the response format and the tools, so a cached answer never crosses tenants or survives a routing change. A hit is answered without calling a provider and costs `0`; it holds no rate-limit tokens or budget. Errors are never cached, and neither is a stream that ends early (an error, a client that left, or no final usage from the provider). If Redis is down, requests go to the provider as if nothing were cached. Identical non-streamed misses that arrive while the first is still waiting on its provider share that one call (`X-Cache: COALESCED`): each is still rate-limited and budget-checked on its own, but only the first is charged, and an error reaches them all. Coalescing is per gateway instance, so a stampede of identical requests costs at most one call per instance.

A non-streamed request can carry an `Idempotency-Key` header (1–255 printable ASCII characters), so a client that retries after a timeout is never charged twice. The first request with a key runs, and its answer is kept for 24 hours (`GATEWAY_IDEMPOTENCY__TTL_S`). A retry with the same key and the same body gets that answer back unchanged, with `Idempotent-Replayed: true` and `X-Cost-USD: 0`, and nothing runs. A retry while the first is still running gets `409 idempotency_in_progress` with `Retry-After: 1`. The same key with a different body gets `422 idempotency_key_reused`. A request that fails gives its key back, so a retry runs again. Keys are per tenant. A streamed request with a key is refused (`400 invalid_idempotency_key`). If Redis is down, requests with a key get `503 idempotency_unavailable`; requests without one are unaffected.

Every chat request that names a model its key may use produces one usage event, whatever its outcome: an answer, an error, a cache hit, an idempotent replay or a stream cut short. The event records the tenant and key, the alias and the provider model behind it, the status and error code, the cache status, the tokens (and whether they were estimated), the cost, the attempts and fallback, the latency and, for streams, the time to first token. A request that used nothing costs `0`; usage with no price for its model has an unknown cost. Requests refused before that (no key, an invalid body, the requests-per-minute limit, an alias that is out of scope or doesn't exist) have no event. Once the response is finished, the event is appended in the background to the Redis stream `GATEWAY_USAGE__STREAM` (`usage:events`), so recording usage never delays or fails a request. The stream is trimmed to about `GATEWAY_USAGE__MAX_LEN` (1,000,000) entries. If Redis is slow or down, events are lost and logged as `usage_publish_failed`; past `GATEWAY_USAGE__MAX_PENDING` (10,000) sends waiting at once, new events are dropped (`usage_event_dropped`). On shutdown, sends in progress get `GATEWAY_USAGE__DRAIN_TIMEOUT_S` (5 s) to finish. `GATEWAY_USAGE__ENABLED=false` turns usage events off.

A separate process, `gateway worker usage` (the `usage-worker` service in compose), writes the stream into the `usage_events` table, so a slow or down PostgreSQL delays usage rows, never requests. Workers read through a Redis consumer group (`GATEWAY_USAGE__WORKER__GROUP`), up to `GATEWAY_USAGE__WORKER__BATCH` (500) events at a time, and several can run side by side: each event goes to one of them. A batch is inserted in one transaction and acknowledged only after it commits. A worker that dies before acknowledging leaves its batch pending: it reads it again when it restarts under the same name (`GATEWAY_USAGE__WORKER__CONSUMER`, by default its host name), and any other worker takes it over once it has been idle for `GATEWAY_USAGE__WORKER__CLAIM_IDLE_S` (60 s). A batch written twice is harmless: rows are inserted with `ON CONFLICT (id) DO NOTHING`, on an id the gateway gives each event, so each event becomes exactly one row. While PostgreSQL or Redis is down the worker logs `usage_write_failed` and retries; nothing is acknowledged, so nothing is lost. An entry that can never be written (not a usage event, or a row the table's constraints refuse) is moved to `GATEWAY_USAGE__WORKER__DEAD_LETTER_STREAM` (`usage:events:dead`) with the reason, and logged as `usage_event_dead_lettered`, so it can't block the events behind it. On SIGTERM a worker finishes its batch and exits.

The worker also keeps `usage_daily` up to date: requests, errors, tokens and cost per tenant, key, alias and UTC day, so reading usage never scans raw events. Every `GATEWAY_USAGE__WORKER__ROLLUP_INTERVAL_S` (60 s) it recomputes today and the `GATEWAY_USAGE__WORKER__ROLLUP_LOOKBACK_DAYS` (1) days before it from the events, and replaces their totals (`INSERT ... ON CONFLICT DO UPDATE`). A rerun changes nothing, and events written late (a worker catching up after an outage) are counted on the next run, as long as their day is still within the lookback. Days are UTC days, by when the request arrived; an event at exactly midnight counts on the new day. A request counts as an error if it got an error status, or if a stream that had already started failed or was abandoned. A usage with no price for its model adds nothing to the cost. Only one worker rolls up at a time (a PostgreSQL advisory lock); the others skip that round.

`GET /v1/usage` reports what the calling key has used and spent, from the daily rollups, so it lags real time by a minute or two (a request's own cost is in its `X-Cost-USD` at once):

```bash
curl "localhost:8000/v1/usage?from=2026-12-01&to=2026-12-17&group_by=model" \
  -H "Authorization: Bearer $GATEWAY_API_KEY"
```

`from` and `to` are UTC days, both included; by default, the last 30 days up to today. A range may cover up to 366 days. `group_by` is `day` (the default) or `model`, the alias the requests named. Each entry has `requests`, `errors`, `input_tokens`, `output_tokens`, `cached_input_tokens` and `cost_usd` (exact decimal text), and `total` sums the range; days or models with no requests are left out. An admin key may read another key of its own tenant with `key=<prefix>`; a non-admin key gets `403 permission_denied`, and a prefix that isn't in the caller's tenant gets `404 not_found`, the same as one that doesn't exist. If PostgreSQL is down, the answer is `503 usage_unavailable`.

Error responses have the body `{"error": {"type", "code", "message", "request_id", "retryable"}}` and an `X-Should-Retry: true|false` header, which the OpenAI SDKs obey: they retry only errors that can succeed on retry.

### Changing the config

Edit the routing or pricing file, bump its `version`, check it, then tell the gateway to load it:

```bash
gateway config validate config/routing.yaml --pricing config/pricing.yaml    # exits 1, listing every problem
curl -X POST localhost:8000/v1/admin/config/reload -H "Authorization: Bearer $ADMIN_KEY"
# {"routing":{"version":2,"previous":1},"pricing":{"version":1,"previous":1}}
```

`config validate` needs no environment, database or provider keys, so it runs in CI. It accepts every provider the gateway supports. A running gateway accepts only those whose API key is set, so it can still refuse a file that passed.

The reload needs an admin key (`gateway keys create --admin`). Admin keys belong to a tenant, but the config is shared, so a reload affects every tenant. Both files are read again and applied together or not at all. If either has a problem, or changed without a new `version`, the answer is `422 invalid_config` saying what is wrong, and the config in use stays. To roll back, restore the earlier file and reload: a lower version is accepted.

The switch is atomic. A request uses the config it started with to its end, streams included, so a reload drops nothing. Circuit breakers, retry budgets and bulkheads keep their state unless their own section (`breaker`, `retry`, `bulkhead`) changed, in which case that part starts afresh. After a change to `bulkhead`, calls already in flight aren't counted against the new limits.

A reload applies only to the instance that answers it, so with several replicas, call each one (or roll them). Each is logged as `config_reloaded`, or `config_reload_rejected` with the reason, with the versions and the key's prefix, and counted in `gateway_config_reloads_total`. In compose, `config/` is mounted into the gateway, so edits on the host are what it reloads. Environment settings, provider keys included, still need a restart.

### Metrics

`GET /metrics` reports to Prometheus. Like the health probes it needs no API key and is never shed under load. It shows traffic and spend per alias, so block the path at the edge and let only Prometheus reach it.

| Metric | Type | Labels |
| --- | --- | --- |
| `gateway_requests_total` | counter | `alias`, `provider`, `status_class`, `cache` |
| `gateway_request_duration_seconds` | histogram | `alias`, `stream` |
| `gateway_ttft_seconds` (streams) | histogram | `alias`, `provider` |
| `gateway_upstream_attempts_total` | counter | `provider`, `outcome` |
| `gateway_retries_total` | counter | `provider`, `reason` |
| `gateway_fallback_total` | counter | `alias`, `from_provider`, `to_provider` |
| `gateway_circuit_state` (0 closed, 1 half-open, 2 open) | gauge | `provider`, `model` |
| `gateway_inflight_requests` | gauge | `provider` |
| `gateway_tokens_total` | counter | `direction`, `alias` |
| `gateway_cost_usd_total` | counter | `alias`, `provider` |
| `gateway_cache_requests_total` | counter | `result` |
| `gateway_ratelimit_rejections_total` | counter | `reason` (`requests`, `tokens`) |
| `gateway_budget_rejections_total` | counter | `scope` (`key`, `tenant`) |
| `gateway_config_reloads_total` | counter | `outcome` (`ok`, `rejected`) |
| `gateway_usage_events_total` | counter | `outcome` (`published`, `failed`, `dropped`) |
| `gateway_usage_pipeline_lag_seconds` | gauge | none |

Requests are chat requests, refused ones included. A label that doesn't apply is `none`: an alias that doesn't exist (so clients can't create series), or the provider of a cached answer. No label names a key or a tenant; those numbers are in `GET /v1/usage`. A stream that fails midway counts as `2xx`, because its status was already sent: watch `gateway_upstream_attempts_total` for those. The usage lag is the age of the oldest usage event not yet in PostgreSQL. Every instance reports the same value (aggregate with `max`), and it is absent while Redis can't be reached.

### Traces

With `GATEWAY_TRACING__ENABLED=true`, every request becomes an OpenTelemetry trace, sent over OTLP/HTTP to `GATEWAY_TRACING__ENDPOINT` (a collector, or Jaeger directly). Under the request's span there is one span per upstream attempt, so a failure, its retry and the fallback that answered are visible side by side:

```
POST /v1/chat/completions      gateway.alias=fast  gateway.attempts=3  gateway.fallback_used=true
├── chat mock-small            attempt 1   outcome=server
├── chat mock-small            attempt 2   outcome=server   retry_reason=server_error
└── chat mock-large            attempt 3   outcome=ok
```

Each attempt span carries the provider, model, attempt number, retry reason, breaker state, tokens used and, after a timeout, which limit was hit (`gateway.timeout`: `connect`, `read`, `ttft`, `idle`, `total` or `deadline`). A candidate skipped for an open breaker or a full bulkhead is an event on the request's span. Spans never contain prompts, answers, keys or tenants.

Every log line of a traced request has its `trace_id`. A `traceparent` header from the caller is honoured and passed on to the provider, so a caller that traces also decides whether its requests are sampled; baggage is not passed on. Health probes and `/metrics` are not traced. If the collector is down, spans are lost and requests are unaffected.

### Stopping and rolling deploys

On SIGTERM the gateway stops without cutting anyone off:

1. `/readyz` answers 503 `draining` at once, while requests are still served for `GATEWAY_SHUTDOWN__READINESS_DELAY_S` (5 s). That is the time a load balancer needs to notice and send traffic elsewhere. Set it to at least the probe interval times the failures the balancer waits for.
2. It stops accepting connections. Requests in flight, streams included, get `GATEWAY_SHUTDOWN__DRAIN_TIMEOUT_S` (60 s) to finish; whatever is left is cancelled.
3. Cancelled requests settle their budgets, usage events and traces are sent, and the clients close.

Give the orchestrator a grace period that covers the two settings plus 25 s (`terminationGracePeriodSeconds` in Kubernetes, `stop_grace_period` in compose), or it will kill the gateway halfway. Requests may run up to `GATEWAY_DEADLINE__MAX_S`, so raise the drain timeout if clients ask for long deadlines. Ctrl+C skips the delay, and a second one stops at once. This needs `python -m gateway`, as the image runs it: started with the `uvicorn` command instead, the readiness step and the time limit are missing.

### With Docker

```bash
docker compose up --build --wait     # gateway :8000, mock-a :9101, mock-b :9102, postgres :5432, redis :6379,
                                     # grafana :3000, prometheus :9090, jaeger :16686
curl http://127.0.0.1:8000/readyz
MOCK_A_SCENARIO=primary_down docker compose up --wait   # start mock-a broken
docker compose down
```

The gateway starts only once PostgreSQL and Redis report healthy. Both keep their data in named volumes (`docker compose down -v` wipes them) and listen on localhost only. Set `POSTGRES_PASSWORD` for anything beyond local dev.

The images run as a non-root user on a read-only filesystem. `docker build .` builds the gateway image; the mock is the `mock` target.

### Dashboard and traces

`docker compose up` also starts Prometheus, Grafana and Jaeger, connected to the gateway and listening on localhost only:

- **Grafana**, <http://localhost:3000>: the dashboard below, no login needed. It covers traffic, latency, time to first token, fallbacks, circuit breakers, cache, tokens and cost, filtered by alias.
- **Jaeger**, <http://localhost:16686>: one trace per request. Search the service `llm-gateway` for the attribute `gateway.attempts=3` to find requests that needed a retry or a fallback. Traces are kept in memory only.
- **Prometheus**, <http://localhost:9090>: the raw metrics.

To see something happen, send traffic and break the provider:

```bash
docker compose exec gateway gateway tenants create demo
KEY=$(docker compose exec -T gateway gateway keys create --tenant demo --name demo --all-aliases)
while sleep 0.2; do
  curl -s -o /dev/null localhost:8000/v1/chat/completions -H "Authorization: Bearer $KEY" \
    -H "content-type: application/json" -d '{"model": "smart", "messages": [{"role": "user", "content": "hi"}]}'
done

# in another terminal: an outage, then the recovery
curl -X POST localhost:9101/_mock/scenario -H "content-type: application/json" -d '{"name": "primary_down"}'
curl -X DELETE localhost:9101/_mock/scenario
```

![The Grafana dashboard during a simulated provider outage: server errors rise, both circuit breakers open, then close once the provider is back](docs/images/dashboard.png)

A request that failed twice with 503 and was then answered, in Jaeger:

![A Jaeger trace with three attempt spans under one request: two failed with 503, the third succeeded](docs/images/trace.png)

The dashboard is code: [observability/grafana/dashboards/gateway.json](observability/grafana/dashboards/gateway.json). Edits in Grafana's UI can't be saved there, so export the changed JSON over that file; Grafana reloads it within 15 s. Set `GRAFANA_PASSWORD` to change the `admin` password from its dev default.

### Mock provider

`mock_provider/` is a fake, OpenAI-compatible LLM provider used by the tests. It needs no API key and its replies are deterministic.

```bash
uv run uvicorn mock_provider.app:app --port 9000
curl http://127.0.0.1:9000/v1/chat/completions -H "content-type: application/json"   -d '{"model": "mock-small", "messages": [{"role": "user", "content": "hi"}]}'
```

It can fail on purpose. Per request, with headers:

| Header | Effect |
| --- | --- |
| `X-Mock-Latency-Ms: 300` | wait 300 ms before answering |
| `X-Mock-Jitter-Ms: 100` | plus a random 0–100 ms |
| `X-Mock-Status: 503` | answer 503 (always, unless an error rate is also given) |
| `X-Mock-Error-Rate: 0.3` | fail 30% of requests (with `X-Mock-Status`, or 500) |
| `X-Mock-Retry-After: 5` | add `Retry-After: 5` to error responses (e.g. with `X-Mock-Status: 429`) |
| `X-Mock-Failure: malformed` | fail with a 200 whose body is broken JSON |
| `X-Mock-Failure: reset` | fail by dropping the connection mid-response |
| `X-Mock-Failure: hang` | fail by never answering (until the client disconnects) |
| `X-Mock-TTFT-Ms: 2000` | streams only: start at once, but wait 2 s before the first chunk |
| `X-Mock-Chunk-Delay-Ms: 100` | streams only: wait 100 ms before each later chunk |
| `X-Mock-Cut-After-Chunks: 3` | streams only: drop the connection after 3 events |

Named scenarios set several faults at once:

```bash
curl -X POST localhost:9000/_mock/scenario -H "content-type: application/json" -d '{"name": "primary_down"}'
curl localhost:9000/_mock/scenarios          # list them all
curl -X DELETE localhost:9000/_mock/scenario  # back to healthy
MOCK_SCENARIO=flaky_30pct uv run uvicorn mock_provider.app:app --port 9000   # start in one
```

Scenarios: `healthy`, `primary_down`, `flaky_30pct`, `rate_limited`, `slow`, `brownout`, `hanging`, `connection_resets`, `garbage_responses`, `slow_first_token`, `stalled_stream`, `stream_cut`, `outage_recovers`.

Or for every request: `PUT /_mock/faults` with `{"latency_ms": 300, "error_rate": 0.3}`. Add `"recover_after_s": 30` to simulate an outage that ends by itself. `DELETE /_mock/faults` resets. Responses carry `X-Mock-Fault` naming the faults that were injected, and `GET /_mock/stats` counts the chat requests received, the stream events sent, and how streams ended (completed, cut, or cancelled by the client).

## Development

```bash
uv run pre-commit install     # run the checks on every commit
uv run ruff check .           # lint
uv run ruff format .          # format
uv run mypy src mock_provider # type-check (strict)
uv run pytest                 # tests with coverage (gate: 85%)
uv run pre-commit run -a      # everything, on all files
```

### Security scans

[security.yml](.github/workflows/security.yml) runs on every push and pull request, and daily, since most vulnerabilities are published after the code that has them:

- **gitleaks** looks for secrets in the whole git history. Fake values used in tests are allowed one by one in [.gitleaks.toml](.gitleaks.toml).
- **pip-audit** checks every version in `uv.lock`, dev tools included, for known vulnerabilities.
- **Trivy** scans the gateway image, and fails on high and critical vulnerabilities that have a fix. It also writes the image's SBOM (CycloneDX), kept as the run's `sbom` artifact.

GitHub Actions are pinned to commits and the base images to digests, and [Dependabot](.github/dependabot.yml) proposes updates weekly. The dependency check, locally:

```bash
uv export --locked --all-groups --no-emit-project --format requirements-txt -q -o .venv/audit.txt
uv run --only-group audit --isolated pip-audit --strict --disable-pip --require-hashes -r .venv/audit.txt
```

### Database migrations

The schema is versioned with Alembic; the migrations live in `src/gateway/db/migrations/` and ship inside the package. `docker compose up` applies them in a one-shot `migrate` service before the gateway starts.

```bash
uv run python -m gateway.db.migrate                               # upgrade to the latest
uv run alembic revision --autogenerate -m "add budgets"           # after changing a model
uv run alembic upgrade head --sql                                 # print the SQL, run nothing
uv run alembic downgrade -1                                       # undo the last one
```

Both read the database URL from the gateway's settings (`GATEWAY_DATABASE__DSN` or `.env`). A test fails if a model changes without a migration.

The database and Redis tests (`tests/db/`, `tests/redis/`) start a throwaway PostgreSQL or Redis with Testcontainers, so they need Docker running. Without it they are skipped locally; in CI they fail instead.

### Provider tests

Every adapter must pass one shared contract suite
(`tests/providers/test_provider_contract.py`). It replays recorded provider responses
from `tests/fixtures/`, so it needs no network and no keys, and it runs in CI.

Tests that call the real provider APIs are marked `live` and are skipped unless you ask
for them. They use the keys from your environment or `.env`, skip any provider without a
key, and make a few short calls costing well under a cent:

```bash
uv run pytest --live -m live --no-cov
```

They also check that each recorded fixture still matches a live response, so a change in
a provider's API shows up as a failing test rather than in production.

### Chaos suite

`tests/chaos/` starts the whole stack in Docker (two gateways, two mock providers, PostgreSQL, Redis and a usage worker), breaks one part at a time, and checks what callers see. Its 18 scenarios cover failing, hanging and garbage-sending providers, Redis or PostgreSQL going away, a gateway killed under load, a bad config push, and limits, budgets and tenants under pressure.

It needs Docker and takes minutes, so a plain `pytest` skips it:

```bash
uv run pytest tests/chaos --chaos --no-cov                  # every scenario
uv run pytest tests/chaos --chaos --no-cov -m "not slow"    # the fast ones, as in CI
uv run pytest tests/chaos --chaos --no-cov -k redis_down    # one
```

Each run writes what it measured (success rates, latencies, recovery times, costs) to `chaos-results.json`, or to the path given with `--chaos-results`. The stack has its own Compose project name and ports, so it can run beside a normal `docker compose up`, and it is removed afterwards.

## License

Copyright (c) 2026 Akash Gautam. All rights reserved.

This is proprietary software. You may view the source for evaluation, but you may not
copy, modify, distribute or use it without written permission. See [LICENSE](LICENSE).
