import httpx2


async def test_healthz_returns_ok(client: httpx2.AsyncClient) -> None:
    response = await client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_healthz_rejects_other_methods(client: httpx2.AsyncClient) -> None:
    response = await client.post("/healthz")

    assert response.status_code == 405
