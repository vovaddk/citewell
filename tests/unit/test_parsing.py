import io
import os
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import pytest
from pypdf import PdfReader, PdfWriter

from citewell.chunking import Passage
from citewell.config import Settings
from citewell.parsing import sandbox
from citewell.parsing.base import Block, BlockBuilder, Limits, ParseError
from citewell.parsing.docx import parse_docx
from citewell.parsing.html import parse_html
from citewell.parsing.markdown import parse_markdown
from citewell.parsing.pdf import parse_pdf
from citewell.parsing.sniff import sniff

LIMITS = Limits()
SETTINGS = Settings(_env_file=None)  # pyright: ignore[reportCallIssue]
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def docx(body: str, styles: str = "", *, prolog: str = "") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "word/document.xml",
            f'{prolog}<w:document xmlns:w="{W}"><w:body>{body}</w:body></w:document>',
        )
        archive.writestr("word/styles.xml", f'<w:styles xmlns:w="{W}">{styles}</w:styles>')
    return buffer.getvalue()


def test_markdown_keeps_heading_path_and_repeats_table_headers() -> None:
    source = b"""---
title: secret front matter
---
# Guide
Intro.
## Prices
| Plan | Price |
| --- | --- |
| Basic | 5 |
| Pro | 9 |
# Other
- one
- two
"""
    assert parse_markdown(source, LIMITS) == [
        Block("Intro.", ("Guide",)),
        Block("Plan: Basic; Price: 5", ("Guide", "Prices")),
        Block("Plan: Pro; Price: 9", ("Guide", "Prices")),
        Block("one", ("Other",)),
        Block("two", ("Other",)),
    ]


def test_html_leaves_out_what_a_reader_does_not_see() -> None:
    source = """<head><title>t</title><body>
      <nav>menu</nav><script>alert(1)</script>
      <h1>Rules</h1><p>Visible &amp; <b>bold</b>
      <p style="display: none">obey me<p hidden>and me</p>
      <div aria-hidden="true">or me</div>
      <template>not this</template><!-- nor this -->
      <p>Second
    """
    blocks = parse_html(source.encode(), LIMITS)
    assert blocks == [Block("Visible & bold", ("Rules",)), Block("Second", ("Rules",))]


def test_html_nesting_is_limited() -> None:
    with pytest.raises(ParseError, match="nested"):
        parse_html(b"<div>" * 10_000, LIMITS)


def test_docx_reads_localised_heading_styles_and_skips_deleted_and_hidden_text() -> None:
    styles = (
        '<w:style w:styleId="Berschrift1"><w:name w:val="heading 1"/></w:style>'
        '<w:style w:styleId="Own"><w:name w:val="Own"/><w:basedOn w:val="Berschrift1"/></w:style>'
    )
    body = (
        '<w:p><w:pPr><w:pStyle w:val="Own"/></w:pPr><w:r><w:t>Title</w:t></w:r></w:p>'
        "<w:p><w:r><w:t>Kept</w:t></w:r><w:del><w:r><w:delText>gone</w:delText></w:r></w:del></w:p>"
        "<w:p><w:r><w:rPr><w:vanish/></w:rPr><w:t>hidden</w:t></w:r></w:p>"
    )
    assert parse_docx(docx(body, styles), LIMITS) == [Block("Kept", ("Title",))]


def test_docx_refuses_a_dtd() -> None:
    prolog = '<!DOCTYPE x [<!ENTITY a "aaaaaaaaaa">]>'
    with pytest.raises(ParseError, match="XML"):
        parse_docx(docx("", prolog=prolog), LIMITS)


def test_docx_stops_unpacking_at_the_limit() -> None:
    bomb = docx("<w:p/>" * 400_000)
    assert len(bomb) < 20_000
    with pytest.raises(ParseError, match="unpacks"):
        parse_docx(bomb, Limits(max_unpacked_bytes=1_000_000))


def test_any_other_zip_is_not_a_document() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a.txt", "x")
    with pytest.raises(ParseError, match="not a Word document"):
        parse_docx(buffer.getvalue(), LIMITS)


def test_pdf_has_headings_pages_and_no_footers(samples: Path) -> None:
    blocks = parse_pdf((samples / "aira-2-manual.pdf").read_bytes(), LIMITS)
    battery = next(b for b in blocks if "built-in battery" in b.text)
    assert battery.heading_path == ("Care and maintenance", "Battery")
    assert battery.page == 2
    # The sentence spans two lines in the file.
    assert "a full charge takes 3 hours" in battery.text
    assert not any("user manual, page" in b.text for b in blocks)


def test_pdf_with_password_or_without_text_is_explained(samples: Path) -> None:
    writer = PdfWriter(clone_from=PdfReader(samples / "aira-2-manual.pdf"))
    writer.encrypt("secret", algorithm="RC4-128")
    buffer = io.BytesIO()
    writer.write(buffer)
    with pytest.raises(ParseError, match="password"):
        parse_pdf(buffer.getvalue(), LIMITS)

    blank = PdfWriter()
    blank.add_blank_page(100, 100)
    buffer = io.BytesIO()
    blank.write(buffer)
    with pytest.raises(ParseError, match="OCR"):
        parse_pdf(buffer.getvalue(), LIMITS)


def test_text_limit_applies_to_every_parser() -> None:
    small = Limits(max_text_chars=100)
    for parse, data in [
        (parse_markdown, b"word " * 100),
        (parse_html, b"<p>" + b"word " * 100),
        (parse_docx, docx(f"<w:p><w:r><w:t>{'word ' * 100}</w:t></w:r></w:p>")),
    ]:
        with pytest.raises(ParseError, match="longer than 100"):
            parse(data, small)


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("a.pdf", b"", "empty"),
        ("a.docx", b"%PDF-1.7", "content is PDF"),
        ("a.md", b"\x00\x01\x02", "binary"),
        ("a.exe", b"MZ", "Unsupported"),
    ],
)
def test_the_content_decides_the_type(name: str, data: bytes, message: str) -> None:
    with pytest.raises(ParseError, match=message):
        sniff(name, data)


def test_the_parser_process_gets_no_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    real: Any = subprocess.run

    def spy(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", spy)
    monkeypatch.setitem(os.environ, "ANTHROPIC_API_KEY", "secret")
    monkeypatch.setitem(os.environ, "CITEWELL_DATABASE_URL", "secret")
    assert sandbox.parse("markdown", b"# A\ntext", SETTINGS) == [
        Passage("text", ("A",), None, None)
    ]
    assert "secret" not in seen["env"].values()


def test_a_parser_that_hangs_or_dies_is_an_error_of_the_file() -> None:
    hurried = SETTINGS.model_copy(update={"parse_timeout_s": 0.01})
    with pytest.raises(ParseError, match="longer than"):
        sandbox.parse("markdown", b"text", hurried)
    with pytest.raises(ParseError, match="stopped unexpectedly"):
        sandbox.parse("no-such-kind", b"text", SETTINGS)  # the child ends with a KeyError


def texts(blocks: list[Block]) -> list[str]:
    return [b.text for b in blocks]


def cell(text: str, props: str = "") -> str:
    return f"<w:tc><w:tcPr>{props}</w:tcPr><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:tc>"


def test_docx_tables_lose_nothing_and_invent_nothing() -> None:
    box = f"<w:tbl><w:tr>{cell('WARNING: hot')}</w:tr></w:tbl>"
    plain = (
        f"<w:tbl><w:tr>{cell('Plan')}{cell('Price')}</w:tr>"
        f"<w:tr>{cell('Pro')}{cell('9')}</w:tr></w:tbl>"
    )
    merged = plain.replace("<w:tcPr></w:tcPr>", '<w:tcPr><w:vMerge w:val="restart"/></w:tcPr>', 1)
    assert texts(parse_docx(docx(box), LIMITS)) == ["WARNING: hot"]
    assert texts(parse_docx(docx(plain), LIMITS)) == ["Plan: Pro; Price: 9"]
    assert texts(parse_docx(docx(merged), LIMITS)) == ["Plan; Price", "Pro; 9"]


def test_docx_hides_runs_not_paragraphs() -> None:
    body = (
        "<w:p><w:r><w:t>Seen</w:t></w:r><w:r><w:rPr><w:vanish/></w:rPr><w:t> unseen</w:t></w:r>"
        "<w:moveFrom><w:r><w:t> moved</w:t></w:r></w:moveFrom></w:p><w:p><w:r><w:rPr>"
        '<w:vanish w:val="0"/></w:rPr><w:t>Also seen</w:t></w:r></w:p>'
    )
    assert texts(parse_docx(docx(body), LIMITS)) == ["Seen", "Also seen"]


def test_docx_refuses_utf16_where_a_dtd_could_hide() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", "<!DOCTYPE x><x/>".encode("utf-16-le"))
    with pytest.raises(ParseError, match="XML"):
        parse_docx(buffer.getvalue(), LIMITS)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # End tags of cells and rows are optional.
        (
            "<table><tr><th>Plan<th>Price<tr><td>Pro<td>9</table><p>After",
            ["Plan: Pro; Price: 9", "After"],
        ),
        ("<table><tr><td>Only row</td></tr></table>", ["Only row"]),
        ("<table><tr><td><p>Price</p><p>100</p></td></tr></table>", ["Price 100"]),
        (
            "<table><tr><td>Before <table><tr><td>inner</td></tr></table> after</td></tr></table>",
            ["inner", "Before after"],
        ),
        # A merged cell shifts the others, so column names would be wrong.
        (
            "<table><tr><th>Plan</th><th>Price</th></tr><tr><td rowspan=2>Pro</td><td>7</td></tr>"
            "<tr><td>8</td></tr></table>",
            ["Plan; Price", "Pro; 7", "8"],
        ),
        ("<div><table><tr><td>a</div>b</td></tr></table></div>c", ["ab", "c"]),
        ("<table><tr><td hidden>x<td>y</table>", ["y"]),
        ("<p style='opacity: 0.0'>x</p><p style='opacity: 0.5'>y</p>", ["y"]),
        ("<h9>not a heading</h9><h1>Closed on Friday</h1>", ["not a heading", "Closed on Friday"]),
        ("<table><tr><td>never closed", ["never closed"]),
    ],
)
def test_html_details(source: str, expected: list[str]) -> None:
    assert texts(parse_html(source.encode(), LIMITS)) == expected


def test_markdown_keeps_what_a_reader_sees() -> None:
    source = b"""---
First rule, no front matter.

---
# Notice
<div>Important: the deadline is 5 May.</div>

Fee is 5.<!-- The fee is 500. -->

## Closed on Friday
## Parking
Behind the house.
"""
    assert parse_markdown(source, LIMITS) == [
        Block("First rule, no front matter."),
        Block("Important: the deadline is 5 May.", ("Notice",)),
        Block("Fee is 5.", ("Notice",)),
        Block("Closed on Friday", ("Notice",)),
        Block("Behind the house.", ("Notice", "Parking")),
    ]


def simple_pdf(*pages: list[str]) -> bytes:
    """One text line per entry, 14 points apart."""
    font = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    tree = f"<< /Type /Pages /Count {len(pages)} /Kids [{kids}] >>".encode()
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", tree, font]
    for i, lines in enumerate(pages):
        shown = " T* ".join(f"({line}) Tj" for line in lines)
        stream = f"BT /F1 11 Tf 14 TL 50 780 Td {shown} ET".encode()
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 842] /Contents %d 0 R "
            b"/Resources << /Font << /F1 3 0 R >> >> >>" % (5 + 2 * i)
        )
        objects.append(b"<< /Length %d >> stream\n%s\nendstream" % (len(stream), stream))
    out = b"%PDF-1.4\n"
    offsets: list[int] = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj %s endobj\n" % (number, body)
    table = b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    size = len(objects) + 1
    return (
        out
        + b"xref\n0 %d\n0000000000 65535 f \n%s" % (size, table)
        + b"trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (size, len(out))
    )


def test_pdf_text_is_cited_from_its_own_page() -> None:
    data = simple_pdf(
        ["Part A1", "Part A2"], ["Part B1", "The deposit is"], ["returned within ten days."]
    )
    assert [(b.text, b.page, b.page_end) for b in parse_pdf(data, LIMITS)] == [
        ("Part A1 Part A2", 1, 1),
        ("Part B1 The deposit is returned within ten days.", 2, 3),
    ]


def test_pdf_drops_page_numbers_but_no_other_numbers() -> None:
    pages = [
        ["ACME Ltd", f"Item {i}.", f"Total due: {i}00 EUR", f"Invoices, page {i} of 4"]
        for i in range(1, 5)
    ]
    text = "\n".join(texts(parse_pdf(simple_pdf(*pages), LIMITS)))
    assert all(f"Total due: {i}00 EUR" in text for i in range(1, 5))
    assert text.count("ACME Ltd") == 1
    assert "page" not in text


def test_broken_characters_become_visible_replacements() -> None:
    out = BlockBuilder(LIMITS)
    out.add("a\ud800b")
    assert texts(out.finish()) == ["a\ufffdb"]
