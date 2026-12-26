from citewell import retrieval
from citewell.config import Settings
from citewell.db import Sessions
from citewell.embeddings import HashingEmbedder
from citewell.retrieval import Hit, Mode
from conftest import Ingest, Space


async def search(
    sessions: Sessions, space: Space, settings: Settings, query: str, mode: Mode = "hybrid"
) -> list[Hit]:
    embedder = HashingEmbedder()
    async with sessions() as session:
        return await retrieval.search(
            session,
            space.viewer.principal,
            query,
            embedder.embed_query(query),
            embedder.name,
            settings,
            mode=mode,
        )


async def test_text_search_knows_word_forms_in_both_languages(
    sessions: Sessions, space: Space, settings: Settings, ingest: Ingest
) -> None:
    await ingest(space.editor.principal, "a.md", "# Відпустка\n\nПрацівники мають 24 дні.")
    await ingest(space.editor.principal, "b.md", "# Policies\n\nLaptops are encrypted.")
    ukrainian = await search(
        sessions, space, settings, "Скільки триває відпустка працівника?", "text"
    )
    english = await search(sessions, space, settings, "Is my laptop encrypted by policy?", "text")
    assert [h.document for h in ukrainian] == ["a.md"]
    assert [h.document for h in english] == ["b.md"]


async def test_fusion_puts_what_both_searches_like_first(
    sessions: Sessions, space: Space, settings: Settings, ingest: Ingest
) -> None:
    for i in range(6):
        await ingest(space.editor.principal, f"{i}.md", f"# Topic {i}\n\nNotes about cable {i}.")
    await ingest(space.editor.principal, "best.md", "# Router\n\nReset the router with a pin.")
    hits = await search(sessions, space, settings, "reset the router")
    assert hits[0].document == "best.md"
    assert hits[0].score == 2 / 61  # rank 1 in both lists
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


async def test_one_chance_word_adds_nothing_to_the_fused_score(
    sessions: Sessions, space: Space, settings: Settings, ingest: Ingest
) -> None:
    await ingest(space.editor.principal, "a.md", "# Errors\n\nE07 means that the fan is blocked.")
    long, code = [
        (await search(sessions, space, settings, query))[0].score
        for query in ("What blocked the parcel delivery yesterday?", "E07")
    ]
    assert long == 1 / 61  # the vector rank only
    assert code == 2 / 61


async def test_queries_without_words_are_harmless(
    sessions: Sessions, space: Space, settings: Settings, ingest: Ingest
) -> None:
    await ingest(space.editor.principal, "a.md", "# A\n\nText.")
    assert await search(sessions, space, settings, "?!", "text") == []
    assert await search(sessions, space, settings, "' | !x:* \\", "hybrid")


async def test_vectors_of_another_model_are_ignored(
    sessions: Sessions, space: Space, settings: Settings, ingest: Ingest
) -> None:
    await ingest(space.editor.principal, "a.md", "# A\n\nText.")
    async with sessions() as session:
        hits = await retrieval.search(
            session,
            space.viewer.principal,
            "text",
            HashingEmbedder().embed_query("text"),
            "another-model",
            settings,
            mode="vector",
        )
    assert hits == []
