"""Markdown. A block keeps its source text, so a quote looks the way the author wrote it."""

import re

from markdown_it import MarkdownIt
from markdown_it.token import Token

from citewell.parsing.base import Block, BlockBuilder, Limits
from citewell.parsing.html import read_html
from citewell.parsing.sniff import decode

# Only "key: value" lines and what belongs to them. A file may also start with a plain rule.
_FRONT_MATTER = re.compile(r"\A---\n(?:\w[\w-]*:(?: .*)?\n|[ \t#-].*\n)+?(?:---|\.\.\.)\n")
_LEAVES = {"fence", "code_block"}


def parse_markdown(data: bytes, limits: Limits) -> list[Block]:
    source = decode(data).replace("\r\n", "\n").replace("\r", "\n")
    source = _FRONT_MATTER.sub("", source)
    lines = source.split("\n")
    out = BlockBuilder(limits)
    # The "commonmark" preset limits nesting.
    tokens = MarkdownIt("commonmark").enable("table").parse(source)
    rows: list[list[str]] = []
    in_table = False
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            out.heading(int(token.tag[1]), _inline(tokens[i + 1]))
        elif token.type == "table_open":
            rows, in_table = [], True
        elif token.type == "tr_open":
            rows.append([])
        elif token.type == "table_close":
            out.table(rows, header=True)
            in_table = False
        elif token.type == "inline":
            if in_table:
                rows[-1].append(_inline(token))
            elif tokens[i - 1].type != "heading_open":
                out.add(_inline(token))
        elif token.type == "html_block":
            read_html(token.content, out)
        elif token.type in _LEAVES and token.map:
            out.add("\n".join(lines[token.map[0] : token.map[1]]))
    return out.finish()


def _inline(token: Token) -> str:
    """The source of an inline token without HTML comments, which no reader sees."""
    text = token.content
    for child in token.children or []:
        if child.type == "html_inline" and child.content.startswith("<!--"):
            text = text.replace(child.content, "", 1)
    return text
