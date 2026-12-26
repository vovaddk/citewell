"""HTML. Scripts, page furniture and text hidden by its own attributes are left out.

Style sheets are not evaluated, so text that only a CSS class hides is read like any other.
"""

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

from citewell.parsing.base import Block, BlockBuilder, Limits, ParseError
from citewell.parsing.sniff import decode

_SKIP = {"script", "style", "noscript", "template", "svg", "nav", "head", "iframe", "object"}
_VOID = set(
    """
    area base br col embed hr img input link meta source track wbr
    """.split()
)
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_BLOCK = _HEADINGS | set(
    """
    p div li dt dd section article main header footer aside blockquote pre figure figcaption
    table caption thead tbody tfoot tr td th ul ol dl form body html
    """.split()
)
_TABLE_PARTS = {"table", "thead", "tbody", "tfoot", "tr", "td", "th"}
_HIDDEN_STYLE = re.compile(
    r"display\s*:\s*none|visibility\s*:\s*hidden|"
    r"(?:font-size|opacity)\s*:\s*(?:0+(?:\.0*)?|\.0+)(?=\s*(?:[a-z%;!]|$))",
    re.IGNORECASE,
)
_MAX_DEPTH = 500


@dataclass(slots=True)
class _Table:
    rows: list[list[str]] = field(default_factory=list[list[str]])
    row: list[str] | None = None
    cell: list[str] | None = None
    has_header: bool = False  # the first row is made of <th> only
    irregular: bool = False  # merged cells: a cell's position no longer tells its column


class Reader(HTMLParser):
    def __init__(self, out: BlockBuilder) -> None:
        super().__init__(convert_charrefs=True)
        self._out = out
        self._stack: list[tuple[str, bool]] = []  # tag, whether its content is skipped
        self._text: list[str] = []
        self._tables: list[_Table] = []  # innermost last

    @property
    def _skipping(self) -> bool:
        return bool(self._stack) and self._stack[-1][1]

    @property
    def _cell(self) -> list[str] | None:
        return self._tables[-1].cell if self._tables else None

    def _write(self, text: str) -> None:
        cell = self._cell
        (self._text if cell is None else cell).append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _VOID:
            if tag == "br" and not self._skipping:
                self._write("\n")
            return
        self._close_implied(tag)
        if len(self._stack) >= _MAX_DEPTH:
            raise ParseError("The HTML is nested too deeply.")
        outside = self._skipping
        self._stack.append((tag, outside or tag in _SKIP or _is_hidden(attrs)))
        if outside:
            return
        table = self._tables[-1] if self._tables else None
        if table and tag == "tr":
            self._end_row(table)
            table.row = []
        elif table and tag in {"td", "th"}:
            self._end_cell(table)
            if table.row is None:
                table.row = []
            if not self._skipping:
                table.cell = []
                self._note_cell(table, tag, dict(attrs))
        if self._skipping:
            return
        if tag in _BLOCK:
            if self._cell is None:
                self._flush()
            else:
                self._write(" ")
        if tag == "table":
            self._tables.append(_Table())

    def _close_implied(self, tag: str) -> None:
        """End elements whose end tag is optional and was left out."""
        if tag not in _BLOCK:
            return
        if self._stack and self._stack[-1][0] == "head":
            self._stack.pop()
        # A paragraph or list item ends where the next block starts, closed or not.
        if self._stack and self._stack[-1][0] == "p":
            self._stack.pop()
        if tag == "li" and self._stack and self._stack[-1][0] == "li":
            self._stack.pop()
        ends = {"td": {"td", "th"}, "th": {"td", "th"}, "tr": {"td", "th", "tr"}}.get(tag)
        if ends:
            for depth in range(len(self._stack) - 1, -1, -1):
                if self._stack[depth][0] == "table":
                    break
                if self._stack[depth][0] in ends:
                    del self._stack[depth:]

    def handle_endtag(self, tag: str) -> None:
        depth = -1
        for i in range(len(self._stack) - 1, -1, -1):
            name = self._stack[i][0]
            if name == tag:
                depth = i
                break
            # An end tag inside a table cannot close something outside of it.
            if name == "table" or (name in {"td", "th"} and tag not in _TABLE_PARTS):
                break
        if depth < 0:
            return
        skipped = self._stack[depth][1]
        del self._stack[depth:]
        if skipped:
            return
        table = self._tables[-1] if self._tables else None
        if table and tag in {"td", "th"}:
            self._end_cell(table)
        elif table and tag == "tr":
            self._end_row(table)
        elif table and tag == "table":
            self._end_table()
        elif self._cell is not None:
            if tag in _BLOCK:
                self._write(" ")
        elif tag in _HEADINGS:
            self._out.heading(int(tag[1]), "".join(self._text))
            self._text.clear()
        elif tag in _BLOCK:
            self._flush(preformatted=tag == "pre")

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            pre = any(tag == "pre" for tag, _ in self._stack)
            self._write(data if pre else re.sub(r"\s+", " ", data))

    def close(self) -> None:
        super().close()
        while self._tables:
            self._end_table()
        self._flush()

    def _flush(self, *, preformatted: bool = False) -> None:
        text = "".join(self._text)
        self._text.clear()
        self._out.add(text if preformatted else text.strip())

    @staticmethod
    def _note_cell(table: _Table, tag: str, attrs: dict[str, str | None]) -> None:
        first_row = not table.rows
        if first_row and table.row == []:
            table.has_header = tag == "th"
        elif first_row:
            table.has_header = table.has_header and tag == "th"
        if _is_span(attrs.get("rowspan")) or (first_row and _is_span(attrs.get("colspan"))):
            table.irregular = True

    @staticmethod
    def _end_cell(table: _Table) -> None:
        if table.cell is not None and table.row is not None:
            table.row.append(" ".join("".join(table.cell).split()))
        table.cell = None

    def _end_row(self, table: _Table) -> None:
        self._end_cell(table)
        if table.row:
            table.rows.append(table.row)
        table.row = None

    def _end_table(self) -> None:
        self._flush()  # a caption
        table = self._tables[-1]
        self._end_row(table)
        self._tables.pop()
        self._out.table(table.rows, header=table.has_header and not table.irregular)


def _is_span(value: str | None) -> bool:
    return value is not None and value.strip() not in {"", "1"}


def _is_hidden(attrs: list[tuple[str, str | None]]) -> bool:
    values = dict(attrs)
    return (
        "hidden" in values
        or values.get("aria-hidden") == "true"
        or bool(_HIDDEN_STYLE.search(values.get("style") or ""))
    )


def read_html(source: str, out: BlockBuilder) -> None:
    reader = Reader(out)
    reader.feed(source)
    reader.close()


def parse_html(data: bytes, limits: Limits) -> list[Block]:
    out = BlockBuilder(limits)
    read_html(decode(data), out)
    return out.finish()
