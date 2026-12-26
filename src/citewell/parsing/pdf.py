"""PDF. The format has no headings, so they are inferred from font sizes."""

import io
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from citewell.parsing.base import Block, BlockBuilder, Limits, ParseError

_HEADING_RATIO = 1.15
_MAX_HEADING_CHARS = 150
_SENTENCE_END = re.compile(r"[.!?:;…]['\"»”)]*$")
_PAGE_NUMBER = re.compile(
    r"(?:(?<!\w)(?:page|p\.|pg\.|сторінка|стор\.|с\.)\s*|^\W*|[|·•—–-]\s*)"
    r"\d{1,4}(?:\s*(?:/|of|з|із)\s*\d{1,4})?(?=\W*$)",
    re.IGNORECASE,
)
_BULLET = re.compile(r"^(?:[•▪◦‣–-]|\d{1,3}[.)])\s+")


@dataclass(slots=True)
class _Line:
    page: int
    size: float
    y: float
    text: str


def _page_lines(page: Any, number: int) -> list[_Line]:
    lines: list[_Line] = []

    def visit(text: str, cm: list[float], tm: list[float], _font: object, size: float) -> None:
        if not text:
            return
        # The font size is scaled by the text and page matrices.
        scale = abs(tm[3] or tm[1]) * abs(cm[3] or cm[1])
        real = round(size * (scale or 1), 1)
        y = round(cm[3] * tm[5] + cm[5], 1)
        for i, part in enumerate(text.split("\n")):
            if i > 0 or not lines:
                lines.append(_Line(number, real, y, part))
            else:
                line = lines[-1]
                if part.strip() and not line.text.strip():
                    line.size, line.y = real, y
                line.text += part

    page.extract_text(visitor_text=visit)
    return [line for line in lines if line.text.strip()]


def _repeated(pages: list[list[_Line]]) -> set[str]:
    """Running headers and footers: first or last lines that recur on most pages."""
    if len(pages) < 3:
        return set()
    edges: Counter[str] = Counter()
    for lines in pages:
        if lines:
            edges.update({_edge(lines[0]), _edge(lines[-1])})
    return {text for text, count in edges.items() if count >= max(3, len(pages) * 0.6)}


def _edge(line: _Line) -> str:
    """The line with its page number blanked. Other numbers, such as a total, stay."""
    return _PAGE_NUMBER.sub("#", line.text.strip())


def parse_pdf(data: bytes, limits: Limits) -> list[Block]:
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ParseError("The PDF is protected with a password.")
        if len(reader.pages) > limits.max_pdf_pages:
            raise ParseError(f"The PDF has more than {limits.max_pdf_pages} pages.")
        pages: list[list[_Line]] = []
        chars = 0
        for number, page in enumerate(reader.pages, start=1):
            pages.append(_page_lines(page, number))
            chars += sum(len(line.text) for line in pages[-1])
            if chars > limits.max_text_chars:
                raise ParseError(f"The text is longer than {limits.max_text_chars:,} characters.")
    except ParseError:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
        raise ParseError("The PDF file is damaged.") from error

    lines = [line for page in pages for line in page]
    if not lines:
        raise ParseError("The PDF has no text layer. Scanned pages need OCR first.")

    skip = _repeated(pages)
    sizes: Counter[float] = Counter()
    for line in lines:
        sizes[line.size] += len(line.text)
    body = sizes.most_common(1)[0][0]
    heading_sizes = sorted(
        {ln.size for ln in lines if ln.size >= body * _HEADING_RATIO and _edge(ln) not in skip},
        reverse=True,
    )
    levels = {size: min(level, 6) for level, size in enumerate(heading_sizes, start=1)}

    out = BlockBuilder(limits)
    paragraph: list[str] = []
    previous: _Line | None = None

    def flush() -> None:
        if paragraph:
            out.add(_join(paragraph))
            paragraph.clear()

    heading: list[str] = []
    level = 0

    def flush_heading() -> None:
        if heading:
            out.heading(level, " ".join(heading))
            heading.clear()

    seen: set[str] = set()
    for page_lines in pages:
        for index, line in enumerate(page_lines):
            text = line.text.strip()
            edge = _edge(line)
            if index in {0, len(page_lines) - 1} and edge in skip:
                # A running title is read once, a page number never.
                if edge != text or edge in seen:
                    continue
                seen.add(edge)
            line_level = levels.get(line.size, 0)
            if line_level and len(text) <= _MAX_HEADING_CHARS:
                flush()
                if heading and previous and previous.size != line.size:
                    flush_heading()
                if not heading:
                    out.page, out.page_end = line.page, None
                level = line_level
                heading.append(text)
                previous = line
                continue
            flush_heading()
            if _starts_paragraph(previous, line, text):
                flush()
            if not paragraph:
                out.page = line.page
            out.page_end = line.page
            paragraph.append(text)
            previous = line
    flush()
    flush_heading()
    return out.finish()


def _starts_paragraph(previous: _Line | None, line: _Line, text: str) -> bool:
    if previous is None or _BULLET.match(text):
        return True
    if previous.page != line.page:
        # Only a sentence that clearly goes on is joined: a list must not grow over many pages.
        return bool(_SENTENCE_END.search(previous.text.strip())) or not text[:1].islower()
    return abs(previous.y - line.y) > max(line.size, previous.size) * 1.7


def _join(lines: list[str]) -> str:
    """Undo line wrapping, including words split with a hyphen."""
    result = lines[0]
    for line in lines[1:]:
        if re.search(r"[^\W\d_]-$", result) and line[:1].islower():
            result = result[:-1] + line
        else:
            result = f"{result} {line}"
    return result
