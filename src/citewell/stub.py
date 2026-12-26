"""An offline stand-in for the Claude API, for the demo and the tests.

It is not a language model. It speaks the same streaming protocol through the real SDK, so all
the code around the model runs for real, but the "answer" is just the stored sentence that
shares the most words with the question. Nothing it returns says anything about Claude.
"""

import json
from collections.abc import Callable, Iterator
from typing import Any

import httpx2
from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient

from citewell.textnorm import lexemes

STUB_MODEL = "offline-stub"

type Json = dict[str, Any]
type Reply = Callable[[Json], Iterator[Json]]


def citation(results: list[Json], index: int, first: int, last: int) -> Json:
    """A well-formed citation of blocks ``first`` to ``last`` (exclusive) of a search result."""
    result = results[index]
    return {
        "type": "search_result_location",
        "cited_text": "".join(block["text"] for block in result["content"][first:last]),
        "source": result["source"],
        "title": result["title"],
        "search_result_index": index,
        "start_block_index": first,
        "end_block_index": last,
    }


def search_results(body: Json) -> list[Json]:
    return [b for b in body["messages"][0]["content"] if b["type"] == "search_result"]


def message(
    *blocks: tuple[str, list[Json]],
    stop_reason: str = "end_turn",
    model: str = STUB_MODEL,
    usage: Json | None = None,
    stop_details: Json | None = None,
) -> Iterator[Json]:
    """The event stream of a message made of (text, citations) blocks."""
    usage = usage or {"input_tokens": 0, "output_tokens": 0}
    yield {
        "type": "message_start",
        "message": {
            "id": "msg_stub",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {**usage, "output_tokens": 0},
        },
    }
    for index, (text, citations) in enumerate(blocks):
        yield {
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "text", "text": "", "citations": []},
        }
        for start in range(0, len(text), 24):
            delta = {"type": "text_delta", "text": text[start : start + 24]}
            yield {"type": "content_block_delta", "index": index, "delta": delta}
        for item in citations:
            delta = {"type": "citations_delta", "citation": item}
            yield {"type": "content_block_delta", "index": index, "delta": delta}
        yield {"type": "content_block_stop", "index": index}
    yield {
        "type": "message_delta",
        "delta": {
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "stop_details": stop_details,
        },
        "usage": usage,
    }
    yield {"type": "message_stop"}


def quote_best_sentence(body: Json) -> Iterator[Json]:
    """Quote the sentence with the largest word overlap, or give up below one third."""
    question = body["messages"][0]["content"][-1]["text"].removeprefix("Question: ")
    wanted = set(lexemes(question))
    results = search_results(body)
    best, where = 0.0, (0, 0)
    for i, result in enumerate(results):
        title = set(lexemes(result["title"]))
        for j, block in enumerate(result["content"]):
            found = set(lexemes(block["text"]))
            overlap = len(wanted & found) + 0.5 * len(wanted & (title - found))
            if overlap > best:
                best, where = overlap, (i, j)
    if not wanted or best / len(wanted) < 1 / 3:
        return message(("NOT_FOUND", []))
    i, j = where
    sentence = results[i]["content"][j]["text"].strip()
    return message((sentence, [citation(results, i, j, j + 1)]))


def stub_client(reply: Reply = quote_best_sentence) -> AsyncAnthropic:
    """The real SDK client on a transport that never opens a connection."""

    def handle(request: httpx2.Request) -> httpx2.Response:
        events = reply(json.loads(request.content))
        payload = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        headers = {"content-type": "text/event-stream", "request-id": "req_stub"}
        return httpx2.Response(200, headers=headers, content=payload.encode())

    return AsyncAnthropic(
        api_key="offline",
        base_url="http://stub.invalid",
        max_retries=0,
        http_client=DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handle)),
    )
