"""Decide the file type from the bytes. The name only separates HTML from Markdown."""

from typing import Literal

from citewell.parsing.base import ParseError

type Kind = Literal["pdf", "docx", "html", "markdown"]

SUPPORTED = "PDF, DOCX, HTML and Markdown"


def sniff(name: str, data: bytes) -> Kind:
    if not data:
        raise ParseError("The file is empty.")
    suffix = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if data.startswith(b"%PDF-"):
        kind: Kind = "pdf"
    elif data.startswith(b"PK\x03\x04"):
        kind = "docx"
    elif suffix in {"html", "htm", "md", "markdown", "txt"}:
        if b"\x00" in data[:4096]:
            raise ParseError("The file is binary, but its name says it is text.")
        return "html" if suffix in {"html", "htm"} else "markdown"
    else:
        raise ParseError(f"Unsupported file type. Supported: {SUPPORTED}.")
    if suffix != kind:
        raise ParseError(f"The content is {kind.upper()}, but the name does not end in .{kind}.")
    return kind


def decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ParseError("The file is not UTF-8 text.") from None
