"""What a request cost, from the token counts the API reports.

A refusal before any output is free in some categories, although its tokens are reported:
https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback/pricing

USD per million tokens from https://platform.claude.com/docs/en/about-claude/pricing, read on
2026-12-26: input, output, cache read, 5-minute cache write.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal

_PRICES: dict[str, tuple[str, str, str, str]] = {
    "claude-opus-5-6": ("4", "20", "0.20", "5"),
    "claude-opus-5-5": ("4", "20", "0.20", "5"),
    "claude-opus-5": ("5", "25", "0.50", "6.25"),
    "claude-opus-4-8": ("5", "25", "0.50", "6.25"),
    "claude-sonnet-5-6": ("2", "10", "0.10", "2.50"),
    "offline-stub": ("0", "0", "0", "0"),
}


# None: the refusal came without a category. A category that is new to us counts as billed.
FREE_REFUSALS = frozenset({"cyber", "cryptanalysis", "general_harms", None})


@dataclass(frozen=True, slots=True)
class Usage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    billed: bool = True


def cost_usd(attempts: Iterable[Usage]) -> Decimal | None:
    """Sum over all attempts, each at its own model's price. None when a price is unknown."""
    total = Decimal(0)
    for usage in attempts:
        if not usage.billed:
            continue
        prices = _PRICES.get(usage.model)
        if prices is None:
            return None
        counts = (
            usage.input_tokens,
            usage.output_tokens,
            usage.cache_read_tokens,
            usage.cache_write_tokens,
        )
        total += sum((Decimal(p) * n for p, n in zip(prices, counts, strict=True)), Decimal(0))
    return (total / 1_000_000).quantize(Decimal("0.000001"))
