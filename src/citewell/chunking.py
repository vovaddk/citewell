"""Group blocks into passages.

A passage never crosses a heading. There is no overlap between passages: overlap would make
one edit touch several passages and let the same sentence be cited from two places. Context
comes from the heading path instead, which is indexed together with the text.

Some boundaries depend on the content of a block, not on its position. After an insertion the
passages fall back into step within a few blocks, and the rest of a long section is not
embedded again.
"""

import hashlib
import re
import zlib
from collections.abc import Iterable
from dataclasses import dataclass

from citewell.parsing.base import Block

TARGET_CHARS = 700
MAX_CHARS = 1_200
_BREAK_FROM = 350  # from this size on, every third block ends its passage
_LONGEST_ABBREVIATION = 10

# A sentence ends at . ! ? … followed by a space and something that starts a sentence.
_SENTENCE = re.compile(r"(?<=[.!?…])[\"'»”)]*\s+(?=[\"'«“(]*[^\W_a-zа-яіїєґ])")
_ABBREVIATION = re.compile(
    r"(?:\b(?:e\.g|i\.e|etc|vs|mr|mrs|ms|dr|no|fig|approx|inc|ltd|st|"
    r"т\.д|т\.п|т\.ч|т\.зв|див|напр|рис|табл|грн|тис|млн|млрд|ст|вул|м|р|п|ім|№)|\b[^\W\d_])\.$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Passage:
    text: str
    heading_path: tuple[str, ...]
    page_start: int | None
    page_end: int | None

    @property
    def content_hash(self) -> str:
        """Identity for change detection. Pages are left out: moving text is not changing it."""
        joined = "\x1f".join((*self.heading_path, "\x1e", self.text))
        return hashlib.sha256(joined.encode()).hexdigest()


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Split text into consecutive spans that cover it completely, one per sentence or line."""
    ends: list[int] = []
    for line in re.finditer(r"[^\n]*\n|[^\n]+$", text):
        for gap in _SENTENCE.finditer(text, line.start(), line.end()):
            # A short window keeps this linear in a long line.
            window = max(line.start(), gap.start() - _LONGEST_ABBREVIATION)
            if not _ABBREVIATION.search(text, window, gap.start()):
                ends.append(gap.end())
        ends.append(line.end())
    spans: list[tuple[int, int]] = []
    start = 0
    for end in ends:
        if text[start:end].strip():
            spans.append((start, end))
            start = end
    if spans and start < len(text):
        spans[-1] = (spans[-1][0], len(text))
    return spans


def _split(text: str) -> list[str]:
    """Break an oversized block at sentences, or at spaces when a sentence is itself too long."""
    pieces: list[str] = []
    for start, end in sentence_spans(text):
        sentence = text[start:end]
        while len(sentence) > MAX_CHARS:
            cut = sentence.rfind(" ", MAX_CHARS // 2, MAX_CHARS)
            cut = MAX_CHARS if cut < 0 else cut + 1
            pieces.append(sentence[:cut])
            sentence = sentence[cut:]
        pieces.append(sentence)
    merged: list[str] = []
    for piece in pieces:
        if merged and len(merged[-1]) + len(piece) <= TARGET_CHARS:
            merged[-1] += piece
        else:
            merged.append(piece)
    return [piece.strip() for piece in merged if piece.strip()]


def chunk(blocks: Iterable[Block]) -> list[Passage]:
    passages: list[Passage] = []
    pending: list[Block] = []

    def flush() -> None:
        if pending:
            pages = [p for b in pending for p in (b.page, b.page_end) if p is not None]
            passages.append(
                Passage(
                    text="\n".join(b.text for b in pending),
                    heading_path=pending[0].heading_path,
                    page_start=min(pages, default=None),
                    page_end=max(pages, default=None),
                )
            )
            pending.clear()

    for block in blocks:
        pieces = [block.text] if len(block.text) <= MAX_CHARS else _split(block.text)
        for piece in pieces:
            size = sum(len(b.text) + 1 for b in pending)
            if pending and (
                pending[0].heading_path != block.heading_path or size + len(piece) > TARGET_CHARS
            ):
                flush()
            pending.append(Block(piece, block.heading_path, block.page, block.page_end))
            if size + len(piece) >= _BREAK_FROM and zlib.crc32(piece.encode()) % 3 == 0:
                flush()
    flush()
    return passages
