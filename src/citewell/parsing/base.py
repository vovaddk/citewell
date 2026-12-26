"""Shared types and limits of the parsers."""

import re
import unicodedata
from dataclasses import dataclass, field


class ParseError(Exception):
    """The file cannot be used. Retrying will not help; the message is shown to the user."""


@dataclass(frozen=True, slots=True)
class Limits:
    max_unpacked_bytes: int = 60 * 1024 * 1024
    max_text_chars: int = 3_000_000
    max_pdf_pages: int = 500


@dataclass(frozen=True, slots=True)
class Block:
    """A paragraph, list item or table row, with the headings above it."""

    text: str
    heading_path: tuple[str, ...] = ()
    page: int | None = None
    page_end: int | None = None  # when it goes on to a later page


_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SURROGATE = re.compile(r"[\ud800-\udfff]")  # from broken font tables; not valid text
_SPACE = re.compile(r"[ \t\r\f\v\u00a0]+")


def clean(text: str) -> str:
    """Drop control characters, collapse spaces, keep line breaks."""
    text = _SURROGATE.sub("\ufffd", _CONTROL.sub("", text))
    text = unicodedata.normalize("NFC", text)
    lines = (_SPACE.sub(" ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


@dataclass(slots=True)
class BlockBuilder:
    """Collects blocks while tracking the current heading path and the size limit."""

    limits: Limits
    blocks: list[Block] = field(default_factory=list[Block])
    page: int | None = None
    page_end: int | None = None
    _headings: list[tuple[int, str]] = field(default_factory=list[tuple[int, str]])
    _chars: int = 0
    _bare_heading: bool = False  # nothing has followed the last heading yet
    _heading_page: int | None = None

    def heading(self, level: int, text: str) -> None:
        text = clean(text).replace("\n", " ")[:300]
        if not text:
            return
        self._count(text)
        if self._headings and level <= self._headings[-1][0]:
            self._keep_bare_heading()
        self._headings = [h for h in self._headings if h[0] < level]
        self._headings.append((level, text))
        self._bare_heading, self._heading_page = True, self.page

    def add(self, text: str) -> None:
        text = clean(text)
        if not text:
            return
        self._count(text)
        self._bare_heading = False
        path = tuple(h[1] for h in self._headings)
        self.blocks.append(Block(text, path, self.page, self.page_end))

    def table(self, rows: list[list[str]], *, header: bool) -> None:
        """One block per row. With a header row, each cell repeats the name of its column.

        A row with another number of cells has merged ones. It gets no names, because a wrong
        name would turn into a wrong fact.
        """
        names = rows[0] if header and len(rows) > 1 else []
        named = [bool(names) and len(row) == len(names) for row in rows]
        start = 1 if any(named[1:]) else 0
        for row, use_names in zip(rows[start:], named[start:], strict=True):
            pairs = zip(names, row, strict=True) if use_names and start else (("", c) for c in row)
            self.add("; ".join(f"{name}: {cell}" if name else cell for name, cell in pairs if cell))

    def finish(self) -> list[Block]:
        self._keep_bare_heading()
        return self.blocks

    def _keep_bare_heading(self) -> None:
        """A heading without any text below it is content: "Closed on Friday"."""
        if self._bare_heading:
            *above, (_, text) = self._headings
            self.blocks.append(Block(text, tuple(h[1] for h in above), self._heading_page))
            self._bare_heading = False

    def _count(self, text: str) -> None:
        self._chars += len(text)
        if self._chars > self.limits.max_text_chars:
            raise ParseError(f"The text is longer than {self.limits.max_text_chars:,} characters.")
