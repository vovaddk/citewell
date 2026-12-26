import uuid
from decimal import Decimal
from typing import Any

import pytest
from anthropic.types.beta import BetaCitationSearchResultLocation

from citewell import answering
from citewell.pricing import Usage, cost_usd
from citewell.retrieval import Hit

HIT = Hit(
    uuid.uuid4(), uuid.uuid4(), "a.md", ("A",), None, None, "First one. Second one. Third.", 1
)
SOURCES = answering._sources([HIT, HIT])  # pyright: ignore[reportPrivateUsage]


def cite(**changes: Any) -> BetaCitationSearchResultLocation:
    values: dict[str, Any] = {
        "type": "search_result_location",
        "cited_text": "Second one. Third.",
        "source": "passage-2",
        "title": "a.md",
        "search_result_index": 1,
        "start_block_index": 1,
        "end_block_index": 3,
    }
    return BetaCitationSearchResultLocation(**{**values, **changes})


def test_a_citation_maps_to_the_exact_span() -> None:
    assert answering.locate(SOURCES, cite()) == (HIT, 11, 29)


@pytest.mark.parametrize(
    "changes",
    [
        {"cited_text": "Second one. Fourth."},
        {"cited_text": ""},
        {"source": "passage-1"},
        {"search_result_index": 2},
        {"search_result_index": -1},
        {"start_block_index": -1},
        {"start_block_index": 2, "end_block_index": 2},
        {"end_block_index": 4},
    ],
)
def test_anything_else_is_not_a_citation(changes: dict[str, Any]) -> None:
    assert answering.locate(SOURCES, cite(**changes)) is None


def test_cost_adds_up_attempts_at_their_own_prices() -> None:
    first = Usage("claude-opus-5-6", 1_000_000, 100_000)
    second = Usage("claude-opus-4-8", 1_000_000, 100_000)
    assert cost_usd([first]) == Decimal("6.000000")
    assert cost_usd([first, second]) == Decimal("13.500000")
    assert cost_usd([first, Usage("some-new-model", 1)]) is None
