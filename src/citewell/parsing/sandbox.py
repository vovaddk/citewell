"""Run a parser in its own process, so a hostile file can only take that process down."""

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict

from citewell.chunking import Passage
from citewell.config import Settings
from citewell.parsing.base import Limits, ParseError

_KEEP_ENV = ("SYSTEMROOT", "PATH", "LANG", "LC_ALL")


def parse(kind: str, data: bytes, settings: Settings) -> list[Passage]:
    """Blocking. Raises :class:`ParseError` for files that can never be read."""
    limits = Limits(settings.max_unpacked_bytes, settings.max_text_chars, settings.max_pdf_pages)
    options = {
        "kind": kind,
        "limits": asdict(limits),
        "memory": settings.parse_memory_bytes,
        "cpu_s": int(settings.parse_timeout_s) + 1,
    }
    command = [sys.executable, "-I", "-m", "citewell.parsing.child", json.dumps(options)]
    env = {name: os.environ[name] for name in _KEEP_ENV if name in os.environ}
    # Output goes to a file, not a pipe, so its size can be checked before it is read.
    with tempfile.TemporaryFile() as source, tempfile.TemporaryFile() as output:
        source.write(data)
        source.seek(0)
        try:
            done = subprocess.run(  # noqa: S603 - fixed command, no shell
                command,
                stdin=source,
                stdout=output,
                stderr=subprocess.DEVNULL,
                env=env,
                timeout=settings.parse_timeout_s,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise ParseError(
                f"Reading the file took longer than {settings.parse_timeout_s:.0f} seconds."
            ) from None
        if done.returncode != 0:
            raise ParseError("The file could not be read: the parser stopped unexpectedly.")
        # JSON escapes a non-ASCII character to at most 12 bytes.
        if os.fstat(output.fileno()).st_size > settings.max_text_chars * 13 + 10_000_000:
            raise ParseError("The parser produced too much output.")
        output.seek(0)
        result = json.loads(output.read())
    if "error" in result:
        raise ParseError(result["error"])
    return [Passage(text, tuple(path), *pages) for text, path, *pages in result["passages"]]
