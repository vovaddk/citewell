"""DOCX, read straight from its XML.

Only two members of the archive are opened, each with a hard size limit, so a zip bomb or a
macro in any other member is never unpacked.
"""

import io
import re
import zipfile
from collections.abc import Iterator
from xml.etree import ElementTree as ET

from citewell.parsing.base import Block, BlockBuilder, Limits, ParseError

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_IGNORED = {
    f"{_W}moveFrom",
    "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback",  # a second copy
}
_HEADING_NAME = re.compile(r"^heading (\d)$", re.IGNORECASE)


def _read(archive: zipfile.ZipFile, name: str, limits: Limits) -> ET.Element | None:
    try:
        member = archive.open(name)
    except KeyError:
        return None
    with member:
        data = member.read(limits.max_unpacked_bytes + 1)
    if len(data) > limits.max_unpacked_bytes:
        raise ParseError("The document unpacks to more data than allowed.")
    # Word never writes a DTD. Refusing it rules out entity expansion and external entities.
    if (
        b"\x00" in data  # UTF-16, in which the next two checks would find nothing
        or b"<!DOCTYPE" in data
        or b"<!ENTITY" in data
        or not data.lstrip(b"\xef\xbb\xbf").startswith(b"<")
    ):
        raise ParseError("The document contains XML that Word does not produce.")
    return ET.fromstring(data)  # noqa: S314 - bounded, and DTDs are refused above


def _heading_styles(styles: ET.Element | None) -> dict[str, int]:
    """Style id -> level. Ids are localised, names are not, and a style can inherit its level."""
    if styles is None:
        return {}
    levels: dict[str, int] = {}
    parents: dict[str, str] = {}
    for style in styles.iter(f"{_W}style"):
        style_id = style.get(f"{_W}styleId", "")
        name = style.find(f"{_W}name")
        match = _HEADING_NAME.match(name.get(f"{_W}val", "") if name is not None else "")
        outline = style.find(f"{_W}pPr/{_W}outlineLvl")
        based_on = style.find(f"{_W}basedOn")
        if match:
            levels[style_id] = int(match[1])
        elif outline is not None and outline.get(f"{_W}val", "9").isdigit():
            level = int(outline.get(f"{_W}val", "9"))
            if level < 9:
                levels[style_id] = level + 1
        elif based_on is not None:
            parents[style_id] = based_on.get(f"{_W}val", "")
    for style_id in parents:
        current, seen = style_id, set[str]()
        while current in parents and current not in seen:
            seen.add(current)
            current = parents[current]
        if current in levels:
            levels[style_id] = levels[current]
    return levels


def _is_on(parent: ET.Element, path: str) -> bool:
    """A Word switch: present means on, unless its value says otherwise."""
    switch = parent.find(path)
    return switch is not None and switch.get(f"{_W}val", "1") not in {"0", "false", "off"}


def _text(element: ET.Element) -> str:
    """Visible text. Hidden runs, moved-away text and deleted text (<w:delText>) stay out."""
    parts: list[str] = []
    for node in element:
        if node.tag == f"{_W}t":
            parts.append(node.text or "")
        elif node.tag == f"{_W}tab":
            parts.append(" ")
        elif node.tag in {f"{_W}br", f"{_W}cr"}:
            parts.append("\n")
        elif node.tag in _IGNORED or (node.tag == f"{_W}r" and _is_on(node, f"{_W}rPr/{_W}vanish")):
            continue
        else:
            text = _text(node)
            # Paragraphs inside a paragraph belong to a text box.
            parts.append(f"\n{text}\n" if node.tag == f"{_W}p" else text)
    return "".join(parts)


def _children(element: ET.Element, *tags: str) -> Iterator[ET.Element]:
    """Children with these tags in reading order, looking through content controls."""
    for child in element:
        if child.tag in tags:
            yield child
        elif child.tag in {f"{_W}sdt", f"{_W}sdtContent"}:
            yield from _children(child, *tags)


def parse_docx(data: bytes, limits: Limits) -> list[Block]:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if len(archive.infolist()) > 5_000:
                raise ParseError("The document has too many parts.")
            document = _read(archive, "word/document.xml", limits)
            styles = _read(archive, "word/styles.xml", limits)
    except (
        zipfile.BadZipFile,
        ET.ParseError,
        NotImplementedError,
        RuntimeError,
        EOFError,
    ) as error:
        raise ParseError("The DOCX file is damaged or encrypted.") from error
    body = document.find(f"{_W}body") if document is not None else None
    if body is None:
        raise ParseError("The archive is not a Word document.")

    levels = _heading_styles(styles)
    out = BlockBuilder(limits)
    for element in _children(body, f"{_W}p", f"{_W}tbl"):
        if element.tag == f"{_W}tbl":
            _table(element, out)
            continue
        style = element.find(f"{_W}pPr/{_W}pStyle")
        level = levels.get(style.get(f"{_W}val", "")) if style is not None else None
        if level:
            out.heading(level, _text(element))
        else:
            out.add(_text(element))
    return out.finish()


def _table(table: ET.Element, out: BlockBuilder) -> None:
    rows: list[list[str]] = []
    irregular = False
    for row in _children(table, f"{_W}tr"):
        cells = list(_children(row, f"{_W}tc"))
        irregular = irregular or any(
            cell.find(f"{_W}tcPr/{_W}vMerge") is not None
            or (not rows and cell.find(f"{_W}tcPr/{_W}gridSpan") is not None)
            for cell in cells
        )
        rows.append([" ".join(_cell(cell).split()) for cell in cells])
    # Word marks header rows only for page breaks, and rarely. By habit the first row is one.
    out.table(rows, header=not irregular)


def _cell(cell: ET.Element) -> str:
    parts: list[str] = []
    for child in _children(cell, f"{_W}p", f"{_W}tbl"):
        if child.tag == f"{_W}p":
            parts.append(_text(child))
        else:
            parts += [
                _cell(inner)
                for row in _children(child, f"{_W}tr")
                for inner in _children(row, f"{_W}tc")
            ]
    return " ".join(parts)
