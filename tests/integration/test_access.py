"""Nobody finds, opens, cites or changes what they may not read."""

import uuid
from typing import Any

import httpx2
import pytest
from sqlalchemy import select

from citewell import accounts, retrieval
from citewell.config import Settings
from citewell.db import Sessions
from citewell.embeddings import HashingEmbedder
from citewell.models import Chunk, Role
from citewell.retrieval import Mode
from conftest import Connect, Ingest, MakeSpace, Member, Space

SECRET = "# Salaries\n\nThe director earns 9000 crowns."


async def found(
    client: httpx2.AsyncClient,
    member: Member,
    query: str = "director salaries",
    mode: str = "hybrid",
) -> set[str]:
    response = await client.post(
        "/v1/search", json={"query": query, "mode": mode, "top_k": 30}, headers=member.headers
    )
    assert response.status_code == 200, response.text
    return {hit["document_id"] for hit in response.json()}


async def restrict(
    client: httpx2.AsyncClient, member: Member, document: uuid.UUID, *readers: Member
) -> None:
    body: dict[str, Any] = {
        "visibility": "restricted",
        "readers": [str(reader.principal.user_id) for reader in readers],
    }
    response = await client.patch(f"/v1/documents/{document}", json=body, headers=member.headers)
    assert response.status_code == 204, response.text


@pytest.mark.parametrize("mode", ["hybrid", "text", "vector"])
async def test_workspaces_do_not_see_each_other(
    client: httpx2.AsyncClient, make_space: MakeSpace, ingest: Ingest, mode: str
) -> None:
    acme, rival = await make_space("acme"), await make_space("rival")
    ours = await ingest(acme.editor.principal, "pay.md", SECRET)
    theirs = await ingest(rival.editor.principal, "pay.md", SECRET)  # same name, same text
    assert await found(client, acme.admin, mode=mode) == {str(ours)}
    assert await found(client, rival.admin, mode=mode) == {str(theirs)}


async def test_no_endpoint_admits_that_a_foreign_document_exists(
    client: httpx2.AsyncClient, make_space: MakeSpace, ingest: Ingest, sessions: Sessions
) -> None:
    acme, rival = await make_space("acme"), await make_space("rival")
    document = await ingest(acme.editor.principal, "pay.md", SECRET)
    async with sessions() as session:
        chunk = await session.scalar(select(Chunk.id))
    headers = rival.admin.headers
    share = {"visibility": "workspace"}
    responses = [
        await client.get(f"/v1/documents/{document}", headers=headers),
        await client.patch(f"/v1/documents/{document}", json=share, headers=headers),
        await client.post(f"/v1/documents/{document}/retry", headers=headers),
        await client.delete(f"/v1/documents/{document}", headers=headers),
        await client.get(f"/v1/passages/{chunk}", headers=headers),
        await client.delete(f"/v1/keys/{acme.admin.principal.key_id}", headers=headers),
        await client.delete(f"/v1/members/{acme.viewer.principal.user_id}", headers=headers),
        await client.post(
            f"/v1/keys?member={acme.admin.principal.user_id}", json={"name": "x"}, headers=headers
        ),
    ]
    assert [r.status_code for r in responses] == [404] * len(responses)
    assert (await client.get("/v1/documents", headers=headers)).json() == []
    # Nothing happened to it either.
    assert await found(client, acme.viewer) == {str(document)}


async def test_a_restricted_document_is_for_its_owner_admins_and_readers(
    client: httpx2.AsyncClient, space: Space, ingest: Ingest, sessions: Sessions
) -> None:
    document = await ingest(space.editor.principal, "pay.md", SECRET)
    async with sessions() as session:
        chunk = await session.scalar(select(Chunk.id))
    await restrict(client, space.editor, document)

    assert await found(client, space.editor) == {str(document)}
    assert await found(client, space.admin) == {str(document)}
    assert await found(client, space.viewer) == set()
    headers = space.viewer.headers
    assert (await client.get("/v1/documents", headers=headers)).json() == []
    assert (await client.get(f"/v1/passages/{chunk}", headers=headers)).status_code == 404

    await restrict(client, space.editor, document, space.viewer)
    assert await found(client, space.viewer) == {str(document)}
    assert (await client.get(f"/v1/passages/{chunk}", headers=headers)).status_code == 200
    await restrict(client, space.editor, document)
    assert await found(client, space.viewer) == set()


async def test_an_admins_viewer_key_does_not_open_restricted_documents(
    client: httpx2.AsyncClient, space: Space, ingest: Ingest
) -> None:
    document = await ingest(space.editor.principal, "pay.md", SECRET)
    await restrict(client, space.editor, document)
    made = await client.post("/v1/keys", json={"name": "bot"}, headers=space.admin.headers)
    weak = Member(made.json()["key"], space.admin.principal)
    assert (await client.get("/v1/me", headers=weak.headers)).json()["role"] == "viewer"
    assert await found(client, weak) == set()


async def test_the_membership_is_checked_inside_the_query(
    sessions: Sessions, space: Space, ingest: Ingest, settings: Settings
) -> None:
    """Even a caller that was authenticated a moment ago finds nothing after being removed."""
    await ingest(space.editor.principal, "pay.md", SECRET)

    async def search(mode: Mode) -> int:
        async with sessions() as session:
            embedder = HashingEmbedder()
            hits = await retrieval.search(
                session,
                space.viewer.principal,
                "director",
                embedder.embed_query("director"),
                embedder.name,
                settings,
                mode=mode,
            )
        return len(hits)

    assert await search("text") == await search("vector") == 1
    async with sessions.begin() as session:
        await accounts.remove_member(session, space.admin.principal, space.viewer.principal.user_id)
    assert await search("text") == await search("vector") == await search("hybrid") == 0


async def test_a_lower_membership_role_limits_existing_keys(
    client: httpx2.AsyncClient, space: Space, sessions: Sessions
) -> None:
    async with sessions.begin() as session:
        await accounts.set_member(
            session, space.admin.principal, "editor@acme.example", Role.VIEWER
        )
    response = await client.put("/v1/documents/a.md", content=b"x", headers=space.editor.headers)
    assert response.status_code == 403


async def test_a_name_of_a_hidden_document_cannot_be_overwritten(
    client: httpx2.AsyncClient, space: Space, ingest: Ingest, sessions: Sessions
) -> None:
    document = await ingest(space.admin.principal, "pay.md", SECRET)
    await restrict(client, space.admin, document)
    response = await client.put("/v1/documents/pay.md", content=b"x", headers=space.editor.headers)
    assert response.status_code == 409
    async with sessions() as session:
        assert await session.scalar(select(Chunk.text)) == "The director earns 9000 crowns."


async def test_only_the_owner_or_an_admin_manages_a_document(
    client: httpx2.AsyncClient, space: Space, ingest: Ingest
) -> None:
    document = await ingest(space.admin.principal, "rules.md", "# Rules\n\nBe kind.")
    url, headers = f"/v1/documents/{document}", space.editor.headers
    assert (await client.delete(url, headers=headers)).status_code == 403
    share = {"visibility": "restricted"}
    assert (await client.patch(url, json=share, headers=headers)).status_code == 403
    outsider = {"visibility": "restricted", "readers": [str(uuid.uuid4())]}
    assert (await client.patch(url, json=outsider, headers=space.admin.headers)).status_code == 422
    assert (await client.delete(url, headers=space.admin.headers)).status_code == 204


async def test_a_question_sends_only_readable_passages(
    connect: Connect, space: Space, ingest: Ingest
) -> None:
    from citewell.stub import message

    bodies: list[dict[str, Any]] = []

    def spy(body: dict[str, Any]) -> Any:
        bodies.append(body)
        return message(("NOT_FOUND", []))

    client = await connect(spy)
    hidden = await ingest(space.admin.principal, "pay.md", SECRET)
    await restrict(client, space.admin, hidden)
    await ingest(space.admin.principal, "menu.md", "# Menu\n\nThe director likes soup.")
    question = {"question": "What does the director earn?"}
    await client.post("/v1/questions", json=question, headers=space.viewer.headers)
    await client.post("/v1/questions", json=question, headers=space.admin.headers)
    viewer, admin = (str(body) for body in bodies)
    assert "soup" in viewer
    assert "9000" not in viewer
    assert "9000" in admin


async def test_a_reader_cannot_replace_a_restricted_document(
    client: httpx2.AsyncClient, space: Space, ingest: Ingest
) -> None:
    document = await ingest(space.admin.principal, "pay.md", "# Pay\n\nBonus is 10 percent.")
    editor = space.editor.principal.user_id
    shared = await client.patch(
        f"/v1/documents/{document}",
        json={"visibility": "restricted", "readers": [str(editor)]},
        headers=space.admin.headers,
    )
    assert shared.status_code == 204
    for member, code in ((space.editor, 403), (space.admin, 202)):
        reply = await client.put(
            "/v1/documents/pay.md", content=b"Bonus is 90 percent.", headers=member.headers
        )
        assert reply.status_code == code
