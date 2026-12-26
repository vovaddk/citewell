import asyncio
import hashlib
import traceback
from collections.abc import AsyncIterator

import httpx2
import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from citewell.db import Sessions
from citewell.models import ApiKey
from citewell.observability import hide_values
from citewell.worker import Worker
from conftest import Connect, Ingest, Space


async def test_a_key_is_required(client: httpx2.AsyncClient, space: Space) -> None:
    for headers in ({}, {"authorization": "Bearer cw_wrong"}, {"authorization": space.admin.key}):
        assert (await client.get("/v1/me", headers=headers)).status_code == 401
    me = (await client.get("/v1/me", headers=space.viewer.headers)).json()
    assert (me["workspace"], me["role"]) == ("acme", "viewer")


async def test_roles(client: httpx2.AsyncClient, space: Space) -> None:
    viewer, editor = space.viewer.headers, space.editor.headers
    assert (await client.put("/v1/documents/a.md", content=b"x", headers=viewer)).status_code == 403
    for path in ("/v1/members", "/v1/usage", "/v1/audit"):
        assert (await client.get(path, headers=editor)).status_code == 403
        assert (await client.get(path, headers=space.admin.headers)).status_code == 200
    stronger = {"name": "x", "role": "admin"}
    assert (await client.post("/v1/keys", json=stronger, headers=editor)).status_code == 403


async def test_a_key_is_shown_once_and_stored_hashed(
    client: httpx2.AsyncClient, space: Space, sessions: Sessions
) -> None:
    made = (await client.post("/v1/keys", json={"name": "ci"}, headers=space.editor.headers)).json()
    async with sessions() as session:
        row = await session.get_one(ApiKey, made["id"])
        dump = str((await session.execute(text("SELECT * FROM api_keys"))).all())
    assert row.key_hash == hashlib.sha256(made["key"].encode()).digest()
    assert made["key"] not in dump
    listed = (await client.get("/v1/keys", headers=space.editor.headers)).text
    assert made["key"] not in listed

    headers = {"authorization": f"Bearer {made['key']}"}
    assert (await client.get("/v1/me", headers=headers)).status_code == 200
    url = f"/v1/keys/{made['id']}"
    assert (await client.delete(url, headers=space.viewer.headers)).status_code == 404
    assert (await client.delete(url, headers=space.editor.headers)).status_code == 204
    assert (await client.get("/v1/me", headers=headers)).status_code == 401


async def test_the_last_admin_stays(client: httpx2.AsyncClient, space: Space) -> None:
    headers = space.admin.headers
    url = f"/v1/members/{space.admin.principal.user_id}"
    assert (await client.delete(url, headers=headers)).status_code == 409
    demote = {"email": "admin@acme.example", "role": "viewer"}
    assert (await client.post("/v1/members", json=demote, headers=headers)).status_code == 409


async def test_removing_a_member_revokes_their_keys(
    client: httpx2.AsyncClient, space: Space
) -> None:
    url = f"/v1/members/{space.viewer.principal.user_id}"
    assert (await client.delete(url, headers=space.admin.headers)).status_code == 204
    assert (await client.get("/v1/me", headers=space.viewer.headers)).status_code == 401
    back = {"email": "viewer@acme.example", "role": "viewer"}
    await client.post("/v1/members", json=back, headers=space.admin.headers)
    assert (await client.get("/v1/me", headers=space.viewer.headers)).status_code == 401


async def test_upload_status_and_retry(
    client: httpx2.AsyncClient, space: Space, worker: Worker
) -> None:
    headers = space.editor.headers
    first = await client.put("/v1/documents/a.md", content="# A\n\nТекст.", headers=headers)
    assert (first.status_code, first.json()["version"]) == (202, 1)
    url = f"/v1/documents/{first.json()['id']}"
    assert (await client.get(url, headers=headers)).json()["status"] == "queued"
    await worker.run_once()
    document = (await client.get(url, headers=headers)).json()
    assert (document["status"], document["passages"], document["indexed_version"]) == (
        "succeeded",
        1,
        1,
    )
    again = await client.put("/v1/documents/a.md", content="# A\n\nТекст.", headers=headers)
    assert (again.status_code, again.json()["unchanged"]) == (200, True)
    assert (await client.post(f"{url}/retry", headers=headers)).status_code == 409

    await client.put("/v1/documents/a.md", content=b"\xff", headers=headers)
    await worker.run_once()
    document = (await client.get(url, headers=headers)).json()
    assert (document["status"], document["error"]) == ("failed", "The file is not UTF-8 text.")
    assert document["indexed_version"] == 1
    assert (await client.post(f"{url}/retry", headers=headers)).status_code == 202


async def test_uploads_are_limited(connect: Connect, space: Space) -> None:
    client = await connect(max_upload_bytes=1000)
    headers = space.editor.headers

    async def endless() -> AsyncIterator[bytes]:
        while True:
            yield b"x" * 300

    declared = await client.put("/v1/documents/a.md", content=b"x" * 1001, headers=headers)
    assert declared.status_code == 413
    async with asyncio.timeout(10):
        streamed = await client.put("/v1/documents/a.md", content=endless(), headers=headers)
    assert streamed.status_code == 413
    big = {"query": "x" * 70_000}
    assert (await client.post("/v1/search", json=big, headers=headers)).status_code == 413
    for name, content, status in [
        ("a.exe", b"MZ", 415),
        ("a.pdf", b"not a pdf", 415),
        ("a%00.md", b"x", 422),
        ("a%5Cb.md", b"x", 422),
    ]:
        response = await client.put(f"/v1/documents/{name}", content=content, headers=headers)
        assert response.status_code == status, name


async def test_rate_limits_hold_under_parallel_requests(connect: Connect, space: Space) -> None:
    client = await connect(requests_per_minute=5)
    responses = await asyncio.gather(
        *(client.get("/v1/me", headers=space.viewer.headers) for _ in range(12))
    )
    codes = [r.status_code for r in responses]
    # A new minute may begin in between, which allows five more at most.
    assert 5 <= codes.count(200) <= 10
    limited = next(r for r in responses if r.status_code == 429)
    assert 1 <= int(limited.headers["retry-after"]) <= 60
    assert (await client.get("/v1/me", headers=space.admin.headers)).status_code == 200


async def test_questions_have_their_own_limit(connect: Connect, space: Space) -> None:
    client = await connect(questions_per_minute=1)
    body, headers = {"question": "Anything here?"}, space.viewer.headers
    codes = [
        (await client.post("/v1/questions", json=body, headers=headers)).status_code
        for _ in range(3)
    ]
    assert codes[0] == 200
    assert 429 in codes


async def test_actions_leave_an_audit_trail_that_cannot_be_edited(
    client: httpx2.AsyncClient, space: Space, sessions: Sessions, ingest: Ingest
) -> None:
    document = await ingest(space.editor.principal, "a.md", "# A\n\nText.")
    await client.post("/v1/questions", json={"question": "Text?"}, headers=space.viewer.headers)
    await client.delete(f"/v1/documents/{document}", headers=space.editor.headers)
    events = (await client.get("/v1/audit", headers=space.admin.headers)).json()
    assert [e["action"] for e in events[:3]] == [
        "document.delete",
        "question.ask",
        "document.upload",
    ]
    assert events[0]["actor_id"] == str(space.editor.principal.user_id)
    older = await client.get(f"/v1/audit?before={events[0]['id']}", headers=space.admin.headers)
    assert older.json()[0] == events[1]
    for statement in (
        "UPDATE audit_events SET action = 'x'",
        "DELETE FROM audit_events",
        "TRUNCATE audit_events",
    ):
        with pytest.raises(DBAPIError, match="append-only"):
            async with sessions.begin() as session:
                await session.execute(text(statement))


async def test_usage_adds_up(client: httpx2.AsyncClient, space: Space, ingest: Ingest) -> None:
    await ingest(space.editor.principal, "a.md", "# A\n\nThe sky is green.")
    for question in ("What colour is the sky?", "Who is the president?"):
        body = {"question": question}
        await client.post("/v1/questions", json=body, headers=space.viewer.headers)
    usage = (await client.get("/v1/usage", headers=space.admin.headers)).json()
    assert usage["questions"] == 2
    assert usage["by_status"] == {"answered": 1, "not_found": 1}


async def test_operations_endpoints(connect: Connect, space: Space) -> None:
    client = await connect(metrics_token=_secret("t0ken"))
    assert (await client.get("/healthz")).status_code == 200
    assert (await client.get("/readyz")).status_code == 200
    await client.put("/v1/documents/secret-plan.md", content=b"x", headers=space.editor.headers)
    assert (await client.get("/metrics")).status_code == 401
    metrics = (await client.get("/metrics", headers={"authorization": "Bearer t0ken"})).text
    assert 'route="/v1/documents/{name}"' in metrics
    assert "secret-plan" not in metrics
    assert 'citewell_ingest_jobs{status="queued"} 1.0' in metrics


def _secret(value: str) -> object:
    from pydantic import SecretStr

    return SecretStr(value)


async def test_the_page_runs_under_a_strict_policy(client: httpx2.AsyncClient) -> None:
    page = await client.get("/")
    assert "default-src 'none'" in page.headers["content-security-policy"]
    assert page.headers["x-content-type-options"] == "nosniff"
    script = await client.get("/static/app.js")
    assert script.headers["content-type"].startswith("text/javascript")
    assert "innerHTML" not in script.text


async def test_more_keys_do_not_mean_more_questions(connect: Connect, space: Space) -> None:
    client = await connect(questions_per_minute=1)
    made = await client.post("/v1/keys", json={"name": "second"}, headers=space.viewer.headers)
    second = {"authorization": f"Bearer {made.json()['key']}"}
    codes = [
        (await client.post("/v1/questions", json={"question": "Anything?"}, headers=h)).status_code
        for h in (space.viewer.headers, second)
    ]
    assert codes == [200, 429]


async def test_the_number_of_keys_is_limited(client: httpx2.AsyncClient, space: Space) -> None:
    for _ in range(19):  # the fixture made the first
        made = await client.post("/v1/keys", json={"name": "k"}, headers=space.viewer.headers)
        assert made.status_code == 201
    made = await client.post("/v1/keys", json={"name": "k"}, headers=space.viewer.headers)
    assert made.status_code == 409


async def test_a_weak_key_cannot_revoke_a_strong_one(
    client: httpx2.AsyncClient, space: Space
) -> None:
    made = await client.post("/v1/keys", json={"name": "weak"}, headers=space.admin.headers)
    weak = {"authorization": f"Bearer {made.json()['key']}"}
    strong = space.admin.principal.key_id
    assert (await client.delete(f"/v1/keys/{strong}", headers=weak)).status_code == 403


async def test_control_characters_are_refused(client: httpx2.AsyncClient, space: Space) -> None:
    for path, body in (
        ("/v1/questions", {"question": "What\x00now?"}),
        ("/v1/keys", {"name": "a\x00"}),
    ):
        reply = await client.post(path, json=body, headers=space.viewer.headers)
        assert reply.status_code == 422


async def test_invented_methods_share_one_metric(client: httpx2.AsyncClient) -> None:
    for i in range(5):
        await client.request(f"ODD{i}", "/")
    metrics = (await client.get("/metrics")).text
    assert 'method="other"' in metrics
    assert "ODD" not in metrics


async def test_database_errors_do_not_carry_values(sessions: Sessions) -> None:
    secret = " ".join(("private", "words"))  # a traceback quotes source lines
    for statement in ("SELECT CAST(:v AS int)", "INSERT INTO users (id, email) VALUES (NULL, :v)"):
        try:
            async with sessions() as session:
                await session.execute(text(statement), {"v": secret})
        except DBAPIError:
            event = hide_values(None, "", {"exception": traceback.format_exc()})
            assert secret not in event["exception"]
        else:
            pytest.fail("the statement worked")
