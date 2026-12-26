"""The whole path through the page in a headless Chromium: sign in, upload, ask, open a source."""

import asyncio
import os
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
import uvicorn
from playwright.async_api import Page, async_playwright, expect

from citewell.api.app import create_app
from citewell.config import Settings
from citewell.db import Sessions
from citewell.documents import store_upload
from citewell.embeddings import HashingEmbedder
from citewell.worker import Worker
from conftest import Space

# The worker parses four files first; five seconds are too few on a busy machine or in CI.
expect.set_options(timeout=30_000)


@pytest.fixture
async def url(settings: Settings, worker: Worker) -> AsyncGenerator[str]:
    config = uvicorn.Config(
        create_app(settings, embedder=HashingEmbedder()), port=0, log_config=None, lifespan="on"
    )
    server = uvicorn.Server(config)
    stop = asyncio.Event()
    tasks = [asyncio.create_task(server.serve()), asyncio.create_task(worker.run(stop))]
    async with asyncio.timeout(20):
        while not server.started:  # noqa: ASYNC110 - uvicorn offers no event
            await asyncio.sleep(0.05)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    server.should_exit = True
    stop.set()
    await asyncio.gather(*tasks)


@pytest.fixture
async def page() -> AsyncGenerator[Page]:
    async with async_playwright() as playwright:
        # CITEWELL_TEST_CHROMIUM points to a browser that is already installed.
        browser = await playwright.chromium.launch(
            headless=True, executable_path=os.environ.get("CITEWELL_TEST_CHROMIUM")
        )
        page = await browser.new_page(viewport={"width": 1360, "height": 660})
        yield page
        await browser.close()


async def shoot(page: Page, name: str) -> None:
    """With CITEWELL_SCREENSHOTS=docs the test also takes the pictures of the README."""
    if folder := os.environ.get("CITEWELL_SCREENSHOTS"):
        await page.screenshot(path=f"{folder}/{name}.png")


async def test_from_upload_to_the_cited_passage(
    url: str, page: Page, space: Space, sessions: Sessions, samples: Path
) -> None:
    problems: list[str] = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
    names = ["employee-handbook.md", "регламент-підтримки.docx", "supplier-newsletter.html"]
    async with sessions.begin() as session:
        for name in names:
            data = (samples / name).read_bytes()
            await store_upload(session, space.editor.principal, name, data)

    await page.goto(url)
    await page.get_by_label("API key").fill(space.editor.key)
    await page.get_by_role("button", name="Open workspace").click()
    await expect(page.locator("#who")).to_contain_text("acme")

    await page.locator("#files").set_input_files(samples / "aira-2-manual.pdf")
    documents = page.locator("#documents li")
    await expect(documents.filter(has_text="aira-2-manual.pdf")).to_contain_text("11 passages")
    await expect(documents).to_have_count(4)

    await page.get_by_label("Ask your documents").fill("How long does a full charge take?")
    await page.get_by_role("button", name="Ask", exact=True).click()
    await expect(page.locator("#answer")).to_contain_text("a full charge takes 3 hours")
    await expect(page.locator("#citations li")).to_have_count(1)
    await expect(page.locator("#citations")).to_contain_text("page 2")
    await page.get_by_role("button", name="Open source 1").click()
    await expect(page.locator("#passage mark")).to_contain_text("a full charge takes 3 hours")
    await expect(page.locator("#passage-text")).to_contain_text("The built-in battery lasts")
    await shoot(page, "answer")

    await page.get_by_label("Ask your documents").fill(
        "Який час першої відповіді на тарифі Бізнес?"
    )
    await page.keyboard.press("Enter")
    await expect(page.locator("#citations")).to_contain_text("регламент-підтримки.docx")

    await page.get_by_label("Ask your documents").fill("Which company insures the staff's health?")
    await page.keyboard.press("Enter")
    await expect(page.locator("#outcome")).to_contain_text("do not contain an answer")
    await expect(page.locator("#answer")).to_be_empty()
    await shoot(page, "not-found")
    assert problems == []


async def test_markup_in_documents_stays_text(
    url: str, page: Page, space: Space, sessions: Sessions
) -> None:
    evil = "# Cable <img src=x onerror=alert(1)>\n\nThe cable is `<b id=pwned>red</b>`."
    async with sessions.begin() as session:
        await store_upload(session, space.editor.principal, "<i>cable<i>.md", evil.encode())
    dialogs: list[str] = []
    page.on("dialog", lambda dialog: dialogs.append(dialog.message))
    await page.goto(url)
    await page.get_by_label("API key").fill(space.viewer.key)
    await page.keyboard.press("Enter")
    await expect(page.locator("#documents li")).to_contain_text("<i>cable<i>.md")
    await expect(page.locator("#upload")).to_be_hidden()
    await expect(page.locator("#documents li")).to_contain_text("1 passage,")
    await page.get_by_label("Ask your documents").fill("What colour is the cable?")
    await page.keyboard.press("Enter")
    await expect(page.locator("#answer")).to_contain_text("<b id=pwned>red</b>")
    await page.get_by_role("button", name="Open source 1").click()
    await expect(page.locator("#passage mark")).to_contain_text("<b id=pwned>")
    assert await page.locator("#pwned, main img, main i").count() == 0
    assert dialogs == []


async def test_a_wrong_key_is_explained(url: str, page: Page, space: Space) -> None:
    await page.goto(url)
    await page.get_by_label("API key").fill("cw_wrong")
    await page.keyboard.press("Enter")
    await expect(page.locator("#sign-in-error")).to_contain_text("not valid")
    await expect(page.locator("#workspace")).to_be_hidden()
