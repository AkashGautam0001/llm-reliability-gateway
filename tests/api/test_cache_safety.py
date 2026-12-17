"""Safety of the response cache and request coalescing: the claims an answer must never
break, whatever the traffic.

* An answer never reaches another tenant, from the cache or from a shared call.
* An answer is only ever reused for the same prompt.
* Every upstream call is caused by exactly one response (MISS or BYPASS); HIT and
  COALESCED cost none.
* A failed or cut call caches nothing and leaves nothing behind.
* ``Cache-Control: no-cache`` gets a fresh answer, and neither reads nor writes the cache
  nor joins a shared call.

The provider here numbers its answers (``answer-1``, ``answer-2``...), one per call, so
any answer can be traced to the call, and the request, that produced it.
"""

import asyncio
import json
import uuid
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx2
from fastapi import FastAPI, Request
from hypothesis import given, settings
from hypothesis import strategies as st

from gateway.api.dependencies import authenticate, get_providers
from gateway.api.streaming import DONE_EVENT, sse_body
from gateway.auth.principal import Principal
from gateway.domain import (
    ChatChunk,
    ChatRequest,
    ChatResult,
    ErrorCategory,
    FinishReason,
    Message,
    ProviderError,
    Role,
    TextPart,
    Usage,
    UsageMeter,
)
from gateway.main import create_app
from gateway.providers import CallTimeouts
from gateway.settings import BudgetSettings, CacheSettings, Settings
from tests.conftest import TEST_PRINCIPAL
from tests.fakes import MemoryResponseCache

URL = "/v1/chat/completions"
TENANT_HEADER = "x-test-tenant"
FAILING_PROMPT = "boom"


class NumberingProvider:
    """Answers each call with a new ``answer-N``, after ``delay_s``, and remembers the
    prompt each answer was for. The prompt ``FAILING_PROMPT`` fails instead."""

    name = "mock"

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.prompts: dict[str, str] = {}  # answer -> the prompt it answered
        self.calls = 0
        self.started = asyncio.Event()

    def _answer(self, request: ChatRequest) -> str:
        self.calls += 1
        prompt = request.messages[-1].text
        if prompt == FAILING_PROMPT:
            raise ProviderError(ErrorCategory.BAD_REQUEST, "refused", provider="mock", status=400)
        answer = f"answer-{self.calls}"
        self.prompts[answer] = prompt
        return answer

    async def complete(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> ChatResult:
        self.started.set()  # the call is out; its answer comes after the delay
        await asyncio.sleep(self.delay_s)
        answer = self._answer(request)
        return ChatResult(
            model=model, content=answer, finish_reason=FinishReason.STOP, usage=Usage(3, 2)
        )

    async def stream(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> AsyncIterator[ChatChunk]:
        self.started.set()  # the call is out; its answer comes after the delay
        await asyncio.sleep(self.delay_s)
        answer = self._answer(request)
        yield ChatChunk(content=answer[:4])
        yield ChatChunk(content=answer[4:])
        yield ChatChunk(finish_reason=FinishReason.STOP)
        yield ChatChunk(usage=Usage(3, 2))


def tenant(n: int) -> uuid.UUID:
    return uuid.UUID(int=1000 + n)


def principal_from_header(request: Request) -> Principal:
    """Each request is "authenticated" as the tenant its test header names."""
    n = int(request.headers.get(TENANT_HEADER, "0"))
    return Principal(
        tenant_id=tenant(n),
        tenant_name=f"tenant-{n}",
        key_id=uuid.UUID(int=2000 + n),
        key_prefix=f"{n:012d}",
        scopes=TEST_PRINCIPAL.scopes,
    )


@dataclass
class Gateway:
    app: FastAPI
    client: httpx2.AsyncClient
    provider: NumberingProvider
    cache: MemoryResponseCache


@asynccontextmanager
async def gateway(delay_s: float = 0.05) -> AsyncIterator[Gateway]:
    """The app with an in-memory cache, the numbering provider and per-header tenants.
    Budgets are off: nothing here is about spending, and they'd need a tokenizer."""
    settings = Settings(
        _env_file=None,
        env="test",
        cache=CacheSettings(enabled=True),
        budgets=BudgetSettings(enabled=False),
    )
    app = create_app(settings)
    provider = NumberingProvider(delay_s)
    app.dependency_overrides[authenticate] = principal_from_header
    app.dependency_overrides[get_providers] = lambda: {"mock": provider}
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        cache = MemoryResponseCache()
        app.state.response_cache = cache
        yield Gateway(app, client, provider, cache)


@dataclass(frozen=True)
class Call:
    tenant: int
    prompt: str
    stream: bool = False
    no_cache: bool = False


@dataclass(frozen=True)
class Outcome:
    call: Call
    status: int
    cache: str
    answer: str | None  # None for an error


async def send(gw: Gateway, call: Call) -> Outcome:
    body: dict[str, Any] = {
        "model": "fast",
        "messages": [{"role": "user", "content": call.prompt}],
        "temperature": 0,
        "stream": call.stream,
    }
    headers = {TENANT_HEADER: str(call.tenant)}
    if call.no_cache:
        headers["Cache-Control"] = "no-cache"
    response = await gw.client.post(URL, json=body, headers=headers)
    return Outcome(call, response.status_code, response.headers["x-cache"], answer_of(response))


def answer_of(response: httpx2.Response) -> str | None:
    if response.status_code != 200:
        return None
    if not response.headers["content-type"].startswith("text/event-stream"):
        content: str = response.json()["choices"][0]["message"]["content"]
        return content
    events = [e.removeprefix("data: ") for e in response.text.split("\n\n") if e]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    return "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])


def check_invariants(gw: Gateway, outcomes: list[Outcome]) -> None:
    """Every claim in the module docstring, over everything that was sent."""
    owners: dict[str, set[int]] = {}
    for o in outcomes:
        if o.answer is not None:
            owners.setdefault(o.answer, set()).add(o.call.tenant)
    # No answer ever reached two tenants.
    leaked = {answer: tenants for answer, tenants in owners.items() if len(tenants) > 1}
    assert not leaked, f"answers seen by more than one tenant: {leaked}"
    for o in outcomes:
        if o.call.prompt == FAILING_PROMPT:
            # Errors are never cached: a failing prompt is never a HIT.
            assert o.status == 400 and o.cache != "HIT", o
            continue
        assert o.status == 200, o
        assert o.answer is not None
        # Reused only for the prompt it answered.
        assert gw.provider.prompts[o.answer] == o.call.prompt, o
        if o.call.no_cache:
            assert o.cache == "BYPASS", o
    # A bypass's answer is its own: produced for it, and given to nobody else.
    seen = Counter(o.answer for o in outcomes if o.answer is not None)
    for o in outcomes:
        if o.call.no_cache and o.answer is not None:
            assert seen[o.answer] == 1, o
    # Each upstream call caused by exactly one response; HIT and COALESCED cost none.
    callers = sum(1 for o in outcomes if o.cache in ("MISS", "BYPASS"))
    assert gw.provider.calls == callers
    # Nothing left in flight, and each stored answer is under its own tenant's prefix.
    assert len(gw.app.state.coalescer) == 0
    for key, entry in gw.cache.entries.items():
        assert entry.result.content is not None
        (owner,) = owners[entry.result.content]
        assert key.startswith(f"cache:{tenant(owner)}:"), key


calls = st.builds(
    Call,
    tenant=st.integers(0, 2),
    prompt=st.sampled_from(["p0", "p1", FAILING_PROMPT]),
    stream=st.booleans(),
    no_cache=st.sampled_from([False, False, False, True]),  # now and then
)
# Waves of requests sent all at once; the waves one after another.
waves = st.lists(st.lists(calls, min_size=1, max_size=12), min_size=1, max_size=4)


async def run_waves(schedule: list[list[Call]], delay_s: float) -> None:
    async with gateway(delay_s) as gw:
        outcomes: list[Outcome] = []
        for wave in schedule:
            outcomes += await asyncio.gather(*(send(gw, call) for call in wave))
        check_invariants(gw, outcomes)


@settings(max_examples=40, deadline=None)
@given(schedule=waves, delay_s=st.sampled_from([0.0, 0.01, 0.03]))
def test_no_traffic_breaks_the_invariants(schedule: list[list[Call]], delay_s: float) -> None:
    asyncio.run(run_waves(schedule, delay_s))


# --- the cases most worth watching, one at a time -------------------------------------------


async def test_identical_prompts_from_two_tenants_are_never_shared() -> None:
    async with gateway() as gw:
        wave = [Call(tenant=n % 2, prompt="same") for n in range(10)]
        outcomes = list(await asyncio.gather(*(send(gw, c) for c in wave)))
        later = [await send(gw, Call(tenant=n, prompt="same")) for n in (0, 1)]

        assert gw.provider.calls == 2  # one per tenant, then cache hits
        assert [o.cache for o in later] == ["HIT", "HIT"]
        assert later[0].answer != later[1].answer
        check_invariants(gw, outcomes + later)


async def test_a_failing_leader_poisons_nothing() -> None:
    async with gateway(delay_s=0.05) as gw:
        failed = await asyncio.gather(*(send(gw, Call(0, FAILING_PROMPT)) for _ in range(5)))

        assert gw.provider.calls == 1
        assert Counter(o.cache for o in failed) == {"MISS": 1, "COALESCED": 4}
        assert {o.status for o in failed} == {400}
        assert gw.cache.entries == {}
        assert len(gw.app.state.coalescer) == 0
        # The next identical requests start a call of their own, and it can succeed.
        recovered = await asyncio.gather(*(send(gw, Call(0, "fine")) for _ in range(3)))
        assert {o.status for o in recovered} == {200}
        check_invariants(gw, [*failed, *recovered])


async def test_a_leader_that_leaves_still_answers_its_followers() -> None:
    async with gateway(delay_s=0.1) as gw:
        leader = asyncio.create_task(send(gw, Call(0, "q")))
        await gw.provider.started.wait()
        followers = [asyncio.create_task(send(gw, Call(0, "q"))) for _ in range(3)]
        await asyncio.sleep(0.01)  # the followers have joined the call

        leader.cancel()
        answered = await asyncio.gather(*followers)

        assert leader.cancelled()
        assert {(o.status, o.cache) for o in answered} == {(200, "COALESCED")}
        assert gw.provider.calls == 1
        # The call outlived its leader and stored its answer.
        assert [e.result.content for e in gw.cache.entries.values()] == [answered[0].answer]
        assert len(gw.app.state.coalescer) == 0


async def test_no_cache_neither_joins_nor_overwrites() -> None:
    async with gateway(delay_s=0.05) as gw:
        first = await send(gw, Call(0, "q"))
        fresh = await send(gw, Call(0, "q", no_cache=True))

        assert (first.cache, fresh.cache) == ("MISS", "BYPASS")
        assert fresh.answer != first.answer
        # It never wrote: what is cached is still the first answer.
        assert [e.result.content for e in gw.cache.entries.values()] == [first.answer]

        # Alongside an identical request in flight, it makes its own call.
        gw.cache.entries.clear()
        racing = await asyncio.gather(send(gw, Call(0, "q")), send(gw, Call(0, "q", no_cache=True)))
        assert sorted(o.cache for o in racing) == ["BYPASS", "MISS"]
        assert racing[0].answer != racing[1].answer
        assert gw.provider.calls == 4
        check_invariants(gw, [first, fresh, *racing])


# --- streams cut short --------------------------------------------------------------------


def request() -> ChatRequest:
    return ChatRequest(model="fast", messages=(Message(role=Role.USER, content=(TextPart("q"),)),))


async def chunks(*items: ChatChunk) -> AsyncIterator[ChatChunk]:
    for item in items:
        yield item


def body_for(stored: list[ChatResult], *items: ChatChunk) -> AsyncIterator[bytes]:
    async def store(result: ChatResult) -> None:
        stored.append(result)

    return sse_body(
        None,
        chunks(*items),
        id="chatcmpl-x",
        created=0,
        model="mock-small",
        include_usage=True,
        meter=UsageMeter.for_request(request()),
        store=store,
    )


COMPLETE = (
    ChatChunk(content="Hel"),
    ChatChunk(content="lo"),
    ChatChunk(finish_reason=FinishReason.STOP),
    ChatChunk(usage=Usage(3, 2)),
)


async def test_a_complete_stream_is_stored_once() -> None:
    stored: list[ChatResult] = []

    events = [event async for event in body_for(stored, *COMPLETE)]

    assert events[-1] == DONE_EVENT
    assert [r.content for r in stored] == ["Hello"]


async def test_a_client_that_leaves_mid_stream_stores_nothing() -> None:
    stored: list[ChatResult] = []
    body = body_for(stored, *COMPLETE)

    assert b"Hel" in await anext(body)
    await body.aclose()  # what the server does when the client goes away

    assert stored == []


async def test_a_client_that_leaves_before_done_stores_nothing() -> None:
    """Every chunk relayed, but the client gone before ``[DONE]`` was sent."""
    stored: list[ChatResult] = []
    body = body_for(stored, *COMPLETE)
    sent = [await anext(body) for _ in range(4)]  # the content, finish and usage events

    await body.aclose()

    assert DONE_EVENT not in sent
    assert stored == []


async def test_a_stream_cut_by_the_provider_stores_nothing() -> None:
    stored: list[ChatResult] = []

    async def cut() -> AsyncIterator[ChatChunk]:
        yield ChatChunk(content="Hel")
        raise ProviderError(ErrorCategory.SERVER, "reset", provider="mock", status=200)

    async def store(result: ChatResult) -> None:
        stored.append(result)

    body = sse_body(
        None,
        cut(),
        id="chatcmpl-x",
        created=0,
        model="mock-small",
        include_usage=True,
        meter=UsageMeter.for_request(request()),
        store=store,
    )
    events = [event async for event in body]

    assert b'"error"' in events[-1]
    assert DONE_EVENT not in events
    assert stored == []
