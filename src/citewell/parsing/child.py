"""Entry point of the parser process: file bytes on stdin, passages as JSON on stdout.

It runs with an empty environment (no database URL, no API key) and, on Linux and macOS, with
CPU and memory limits. The parent adds a wall-clock timeout on every platform.
"""

import json
import sys

from citewell.chunking import chunk
from citewell.parsing.base import Limits, ParseError
from citewell.parsing.docx import parse_docx
from citewell.parsing.html import parse_html
from citewell.parsing.markdown import parse_markdown
from citewell.parsing.pdf import parse_pdf

PARSERS = {"pdf": parse_pdf, "docx": parse_docx, "html": parse_html, "markdown": parse_markdown}


def _limit_resources(memory: int, cpu_s: int) -> None:
    if sys.platform == "win32":
        return
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
    if sys.platform == "linux":
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))


def main() -> None:
    options = json.loads(sys.argv[1])
    _limit_resources(options["memory"], options["cpu_s"])
    result: dict[str, object]
    try:
        blocks = PARSERS[options["kind"]](sys.stdin.buffer.read(), Limits(**options["limits"]))
        # Cut into passages here too, so that the time limit covers all work on hostile text.
        result = {
            "passages": [[p.text, p.heading_path, p.page_start, p.page_end] for p in chunk(blocks)]
        }
    except ParseError as error:
        result = {"error": str(error)}
    except (MemoryError, RecursionError):
        result = {"error": "The file needs too much memory to read."}
    sys.stdout.write(json.dumps(result))


if __name__ == "__main__":
    main()
