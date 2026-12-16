"""The public contract of ``POST /v1/chat/completions``.

Black-box: these tests only send HTTP and read HTTP. They import nothing from the
gateway except ``create_app`` and settings (through the shared fixtures), and they use no
dependency overrides. Upstream failures come from the real mock provider, on a real
socket, switched with its admin API. If a refactor keeps these green, clients can't tell.

Changing an expectation here is an API change: it needs a deliberate decision, not a
quick fix to make the suite pass.
"""

import json
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx2
import openai
import pytest
import yaml
from pydantic import AnyHttpUrl

from gateway.settings import LimitsSettings, MockProviderSettings, Settings

URL = "/v1/chat/completions"
ERROR_KEYS = {"type", "code", "message", "request_id", "retryable"}
GATEWAY_HEADERS = ("x-gateway-provider", "x-gateway-model", "x-attempts", "x-fallback-used")
UPSTREAM_TIMEOUT_S = 0.5
MAX_ATTEMPTS = 3


@pytest.fixture
def routing_config(tmp_path: Path) -> Path:
    """The shipped routing config, with short timeouts and backoff so failures are quick."""
    config = yaml.safe_load(Path("config/routing.yaml").read_text(encoding="utf-8"))
    short = {
        "connect_s": UPSTREAM_TIMEOUT_S,
        "ttft_s": UPSTREAM_TIMEOUT_S,
        "idle_s": UPSTREAM_TIMEOUT_S,
        "total_s": UPSTREAM_TIMEOUT_S,
    }
    for alias in config["aliases"].values():
        for candidate in alias["candidates"]:
            candidate["timeouts"] = short
    # A Retry-After longer than cap_s isn't waited for: the 2 s one below is not retried.
    config["retry"] = {"max_attempts": MAX_ATTEMPTS, "base_s": 0.01, "cap_s": 0.05}
    path = tmp_path / "routing.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


@pytest.fixture
def settings(live_url: str, routing_config: Path) -> Settings:
    return Settings(
        _env_file=None,
        env="test",
        routing_config=routing_config,
        limits=LimitsSettings(
            max_body_bytes=4096, max_messages=4, max_content_chars=200, max_output_tokens=100
        ),
        mock=MockProviderSettings(
            base_url=AnyHttpUrl(f"{live_url}/v1"), timeout_s=UPSTREAM_TIMEOUT_S
        ),
    )


SetFaults = Callable[..., Awaitable[None]]


@pytest.fixture
async def upstream(live_url: str) -> AsyncIterator[SetFaults]:
    """Set the live mock's faults for this test; always healthy again afterwards."""
    async with httpx2.AsyncClient(base_url=live_url) as admin:

        async def set_faults(**config: Any) -> None:
            (
                await admin.put("/_mock/faults", json={"error_rate": 1.0, **config})
            ).raise_for_status()

        yield set_faults
        await admin.delete("/_mock/faults")


def chat(**extra: Any) -> dict[str, Any]:
    return {"model": "fast", "messages": [{"role": "user", "content": "hi"}], **extra}


def assert_error_contract(
    response: httpx2.Response, *, status: int, type_: str, code: str, retryable: bool
) -> dict[str, Any]:
    """Every error, whatever its cause, has exactly this shape."""
    assert response.status_code == status, response.text
    assert response.headers["content-type"] == "application/json"
    body = response.json()
    assert set(body) == {"error"}
    error: dict[str, Any] = body["error"]
    assert set(error) == ERROR_KEYS
    assert (error["type"], error["code"], error["retryable"]) == (type_, code, retryable)
    assert isinstance(error["message"], str)
    assert error["message"]
    assert error["request_id"] == response.headers["x-request-id"]
    assert response.headers["x-should-retry"] == ("true" if retryable else "false")
    return error


# --- client errors: never reach the provider ---------------------------------------------------


@dataclass(frozen=True)
class Bad:
    """One malformed request and the error it must produce."""

    status: int
    code: str
    json: Any = None
    content: bytes | None = None
    headers: dict[str, str] = field(default_factory=dict)
    method: str = "POST"
    path: str = URL
    message: str | None = None  # checked exactly when given
    type_: str | None = None  # when it differs from the usual type for the status

    async def send(self, client: httpx2.AsyncClient) -> httpx2.Response:
        if self.json is not None:
            return await client.request(self.method, self.path, json=self.json)
        return await client.request(
            self.method, self.path, content=self.content, headers=self.headers
        )


JSON = {"content-type": "application/json"}

IMAGE_MESSAGE = {
    "role": "user",
    "content": [
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
    ],
}

CLIENT_ERRORS = {
    "invalid-json": Bad(
        400,
        "invalid_request",
        content=b"{nope",
        headers=JSON,
        message="The request body is not valid JSON.",
    ),
    "not-json-content-type": Bad(
        400,
        "invalid_request",
        content=json.dumps(chat()).encode(),
        headers={"content-type": "text/plain"},
        message="The request body must be JSON, sent with Content-Type: application/json.",
    ),
    "empty-body": Bad(
        400, "invalid_request", content=b"", headers=JSON, message="The request body is empty."
    ),
    "array-body": Bad(
        400,
        "invalid_request",
        content=b"[1, 2]",
        headers=JSON,
        message="The request body must be a JSON object.",
    ),
    "missing-messages": Bad(400, "invalid_request", json={"model": "fast"}),
    "empty-messages": Bad(400, "invalid_request", json=chat(messages=[])),
    "unknown-role": Bad(
        400, "invalid_request", json=chat(messages=[{"role": "robot", "content": "x"}])
    ),
    "unknown-parameter": Bad(400, "invalid_request", json=chat(logit_bias={"1": 1})),
    "string-for-bool": Bad(400, "invalid_request", json=chat(stream="yes")),
    "string-for-int": Bad(400, "invalid_request", json=chat(max_tokens="10")),
    "temperature-range": Bad(400, "invalid_request", json=chat(temperature=2.5)),
    "n-above-1": Bad(400, "invalid_request", json=chat(n=2)),
    "too-many-messages": Bad(
        400, "too_many_messages", json=chat(messages=[{"role": "user", "content": "x"}] * 5)
    ),
    "content-too-long": Bad(
        400, "content_too_long", json=chat(messages=[{"role": "user", "content": "x" * 201}])
    ),
    "max-tokens-too-large": Bad(400, "max_tokens_too_large", json=chat(max_tokens=101)),
    "body-too-large": Bad(
        413, "request_too_large", json=chat(messages=[{"role": "user", "content": "x" * 5000}])
    ),
    "wrong-method": Bad(405, "method_not_allowed", method="GET"),
    "trailing-slash": Bad(404, "not_found", json=chat(), path=f"{URL}/"),
    "path-is-case-sensitive": Bad(404, "not_found", json=chat(), path="/V1/chat/completions"),
    "unknown-path": Bad(404, "not_found", json=chat(), path="/v1/completions"),
    "unknown-model": Bad(
        404,
        "model_not_found",
        json=chat(model="gpt-4"),
        type_="invalid_request_error",  # what OpenAI sends for an unknown model
        message="The model 'gpt-4' does not exist.",
    ),
    "no-capable-candidate": Bad(
        400,
        "no_capable_candidate",
        json=chat(messages=[IMAGE_MESSAGE]),  # fast's only model has no vision
        message="No model behind 'fast' can serve this request. It needs: vision.",
    ),
}

ERROR_TYPES = {
    400: "invalid_request_error",
    404: "not_found_error",
    405: "invalid_request_error",
    413: "invalid_request_error",
}


@pytest.mark.parametrize("case", CLIENT_ERRORS.values(), ids=CLIENT_ERRORS.keys())
async def test_client_errors(client: httpx2.AsyncClient, case: Bad) -> None:
    response = await case.send(client)

    error = assert_error_contract(
        response,
        status=case.status,
        type_=case.type_ or ERROR_TYPES[case.status],
        code=case.code,
        retryable=False,
    )
    if case.message is not None:
        assert error["message"] == case.message
    # Nothing was called upstream, so there is nothing to report about it.
    assert not any(name in response.headers for name in GATEWAY_HEADERS)


async def test_only_a_capable_model_serves_a_request(client: httpx2.AsyncClient) -> None:
    """`smart` is 90% mock-small, but only mock-large has vision: an image always goes there."""
    for _ in range(20):
        response = await client.post(URL, json=chat(model="smart", messages=[IMAGE_MESSAGE]))

        assert response.status_code == 200
        assert response.headers["x-gateway-model"] == "mock-large"


async def test_wrong_method_names_the_allowed_one(client: httpx2.AsyncClient) -> None:
    response = await client.get(URL)

    assert response.headers["allow"] == "POST"


async def test_validation_errors_never_echo_the_input(client: httpx2.AsyncClient) -> None:
    planted = "sk-this-must-not-come-back"

    response = await client.post(URL, json=chat(temperature=planted))

    assert response.status_code == 400
    assert planted not in response.text


# --- upstream failures: injected in the real mock ----------------------------------------------


@dataclass(frozen=True)
class Upstream:
    faults: dict[str, Any]
    status: int
    type_: str
    code: str
    retryable: bool
    # Upstream attempts the client is told about (X-Attempts). `fast` has one candidate,
    # so transient failures are retried up to MAX_ATTEMPTS and the rest are tried once.
    attempts: int


R = MAX_ATTEMPTS
UPSTREAM_ERRORS = {
    "500": Upstream({"error_status": 500}, 502, "api_error", "upstream_error", True, R),
    "503": Upstream({"error_status": 503}, 502, "api_error", "upstream_error", True, R),
    "408": Upstream({"error_status": 408}, 504, "api_error", "upstream_timeout", True, R),
    "429": Upstream(
        {"error_status": 429, "retry_after_s": 2},
        503,
        "api_error",
        "upstream_rate_limited",
        True,
        1,  # a 2 s wait is longer than we wait for: no retry
    ),
    "400": Upstream(
        {"error_status": 400}, 400, "invalid_request_error", "invalid_request", False, 1
    ),
    "401-our-key": Upstream({"error_status": 401}, 500, "api_error", "internal_error", False, 1),
    "malformed": Upstream({"failure": "malformed"}, 502, "api_error", "upstream_error", True, 1),
    "connection-reset": Upstream({"failure": "reset"}, 502, "api_error", "upstream_error", True, R),
    "hang": Upstream({"failure": "hang"}, 504, "api_error", "upstream_timeout", True, R),
}


@pytest.mark.parametrize("case", UPSTREAM_ERRORS.values(), ids=UPSTREAM_ERRORS.keys())
async def test_upstream_failures(
    client: httpx2.AsyncClient, upstream: SetFaults, case: Upstream
) -> None:
    await upstream(**case.faults)

    response = await client.post(URL, json=chat())

    error = assert_error_contract(
        response, status=case.status, type_=case.type_, code=case.code, retryable=case.retryable
    )
    assert "Injected fault" not in error["message"]  # the provider's words stay internal
    # The attempts that failed are reported.
    assert response.headers["x-gateway-provider"] == "mock"
    assert response.headers["x-attempts"] == str(case.attempts)


async def test_upstream_retry_after_is_passed_on(
    client: httpx2.AsyncClient, upstream: SetFaults
) -> None:
    await upstream(error_status=429, retry_after_s=2)

    response = await client.post(URL, json=chat())

    assert response.headers["retry-after"] == "2"


# --- success -------------------------------------------------------------------------------


async def test_success_body(client: httpx2.AsyncClient) -> None:
    response = await client.post(URL, json=chat(max_tokens=50))

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    body = response.json()
    assert set(body) == {
        "id",
        "object",
        "created",
        "model",
        "choices",
        "usage",
        "system_fingerprint",
    }
    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-")
    assert isinstance(body["created"], int)
    assert body["model"] == "mock-small"
    (choice,) = body["choices"]
    assert set(choice) == {"index", "message", "finish_reason", "logprobs"}
    assert choice["index"] == 0
    assert choice["finish_reason"] in {"stop", "length", "tool_calls", "content_filter"}
    assert set(choice["message"]) == {"role", "content", "tool_calls", "refusal"}
    assert choice["message"]["role"] == "assistant"
    assert isinstance(choice["message"]["content"], str)
    usage = body["usage"]
    # OpenAI's three counts, plus the gateway's cost (the mock is priced).
    assert set(usage) == {"prompt_tokens", "completion_tokens", "total_tokens", "cost_usd"}
    assert response.headers["x-cost-usd"] == usage["cost_usd"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


async def test_success_headers(client: httpx2.AsyncClient) -> None:
    response = await client.post(URL, json=chat())

    assert response.headers["x-gateway-provider"] == "mock"
    assert response.headers["x-gateway-model"] == "mock-small"
    assert response.headers["x-attempts"] == "1"
    assert response.headers["x-fallback-used"] == "false"
    assert "x-should-retry" not in response.headers  # only errors carry it


@pytest.mark.parametrize(
    ("sent", "echoed"),
    [("client-abc.123", True), ("bad id\twith tab", False), ("x" * 129, False)],
    ids=["valid", "control-character", "too-long"],
)
async def test_request_id_is_echoed_only_when_safe(
    client: httpx2.AsyncClient, sent: str, echoed: bool
) -> None:
    response = await client.post(URL, json=chat(), headers={"x-request-id": sent})

    request_id = response.headers["x-request-id"]
    assert (request_id == sent) is echoed
    if not echoed:
        assert len(request_id) == 32  # a fresh id instead


# --- OpenAI SDK conformance -------------------------------------------------------------------


@pytest.fixture
def sdk(client: httpx2.AsyncClient) -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(
        base_url="http://testserver/v1", api_key="unused", http_client=client, max_retries=0
    )


async def test_sdk_success(sdk: openai.AsyncOpenAI) -> None:
    completion = await sdk.chat.completions.create(
        model="fast", messages=[{"role": "user", "content": "hello"}], max_tokens=20
    )

    assert completion.choices[0].message.content
    assert completion.usage is not None


@pytest.mark.parametrize(
    ("kwargs", "faults", "exception", "code"),
    [
        ({"temperature": 3}, None, openai.BadRequestError, "invalid_request"),
        ({"max_tokens": 500}, None, openai.BadRequestError, "max_tokens_too_large"),
        (
            {"messages": [{"role": "user", "content": "x" * 5000}]},
            None,
            openai.APIStatusError,
            "request_too_large",
        ),
        ({}, {"error_status": 503}, openai.InternalServerError, "upstream_error"),
        ({}, {"error_status": 429}, openai.InternalServerError, "upstream_rate_limited"),
        ({}, {"failure": "hang"}, openai.InternalServerError, "upstream_timeout"),
    ],
    ids=["400", "limit", "413", "502", "503", "504"],
)
async def test_sdk_raises_typed_errors(
    sdk: openai.AsyncOpenAI,
    upstream: SetFaults,
    kwargs: dict[str, Any],
    faults: dict[str, Any] | None,
    exception: type[openai.APIStatusError],
    code: str,
) -> None:
    if faults:
        await upstream(**faults)
    request: dict[str, Any] = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}

    with pytest.raises(exception) as exc_info:
        await sdk.chat.completions.create(**{**request, **kwargs})

    error = exc_info.value
    assert error.code == code
    assert error.request_id is not None  # read by the SDK from X-Request-Id
    assert isinstance(error.body, dict)
    assert error.body["request_id"] == error.request_id


async def test_sdk_obeys_should_retry(client: httpx2.AsyncClient, upstream: SetFaults) -> None:
    """With retries on, the SDK retries a retryable error and not a non-retryable one,
    even though both are 5xx: the x-should-retry header decides, not the status."""
    calls: list[int] = []

    async def count(response: httpx2.Response) -> None:
        if response.request.url.path == URL:
            calls.append(response.status_code)

    client.event_hooks["response"].append(count)
    sdk = openai.AsyncOpenAI(
        base_url="http://testserver/v1", api_key="unused", http_client=client, max_retries=2
    )
    request: dict[str, Any] = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}

    await upstream(error_status=401)  # our provider key is wrong: 500, not retryable
    with pytest.raises(openai.InternalServerError):
        await sdk.chat.completions.create(**request)
    assert calls == [500]

    calls.clear()
    await upstream(error_status=503, retry_after_s=0)  # retryable 502; Retry-After 0: no wait
    with pytest.raises(openai.InternalServerError):
        await sdk.chat.completions.create(**request)
    assert calls == [502, 502, 502]


# --- discoverability ----------------------------------------------------------------------


async def test_route_is_in_the_openapi_schema(client: httpx2.AsyncClient) -> None:
    schema = (await client.get("/openapi.json")).json()

    assert "post" in schema["paths"][URL]
