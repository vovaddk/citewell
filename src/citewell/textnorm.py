"""Word normalisation shared by the index and the queries, for English and Ukrainian.

PostgreSQL ships no Ukrainian dictionary, so stemming happens here and the database gets
ready-made lexemes. The stemmer is chosen per word by its alphabet, which also covers a
Ukrainian text with English terms in it.
"""

import re
import unicodedata
from typing import Any

import snowballstemmer  # pyright: ignore[reportMissingTypeStubs]

_WORD = re.compile(r"[^\W_]+(?:'[^\W\d_]+)*")
_CYRILLIC = re.compile(r"[\u0400-\u04ff]")
_MAX_POSITION = 16_383  # tsvector limit
_MAX_LEXEME = 100

# PostgreSQL's ranking does not weigh down frequent words, so they are dropped instead.
_STOP = frozenset(
    """
    a an and any are as at be been but by can could did do does for from had has have how i
    if in into is it its me my no not of on or our shall should so than that the their them
    then there these they this those to up us was we were what when where which who whom
    whose why will with would you your
    а або але б би був була були було бути в вам вас ваш ви від він вона вони воно все всі г
    де для до є ж же з за зі і із її й його їм їх к коли кого кому куди ли лише ми мій має
    мають може можна можуть мене на над нам нас наш не нема ні ну о об один по при про р са
    себе скільки та так така таке такий там те тебе ти тим то тоді того той тому тут у хто
    хоча це цей ця ці чи чого чим чому ще що щоб щодо як яка яке який яким яких якого якої
    які якщо
    """.split()
)


def _stem(word: str) -> str:
    language = "ukrainian" if _CYRILLIC.search(word) else "english"
    # A stemmer keeps its state between calls, so threads must not share one.
    stemmer: Any = snowballstemmer.stemmer(language)  # pyright: ignore[reportUnknownMemberType]
    return stemmer.stemWord(word)


def words(text: str) -> list[str]:
    """Lower-cased words, with the apostrophe variants unified."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("\u2019", "'").replace("\u02bc", "'").replace("\u0301", "")
    return _WORD.findall(text)


def lexemes(text: str) -> list[str]:
    result: list[str] = []
    for word in words(text):
        if word in _STOP:
            continue
        stem = _stem(word).replace("'", "")
        if stem:
            result.append(stem[:_MAX_LEXEME])
    return result


def to_tsvector(heading: str, body: str) -> str:
    """Text form of a ``tsvector``: heading words weigh A, body words weigh B."""
    positions: dict[str, list[str]] = {}
    position = 0
    for source, weight in ((heading, "A"), (body, "B")):
        for lexeme in lexemes(source):
            position = min(position + 1, _MAX_POSITION)
            entry = positions.setdefault(lexeme, [])
            if len(entry) < 200:  # tsvector keeps at most 255 positions per lexeme
                entry.append(f"{position}{weight}")
    return " ".join(f"'{lexeme}':{','.join(p)}" for lexeme, p in positions.items())


def to_tsquery(text: str, *, every_word: bool = False) -> str:
    """Text form of a ``tsquery``: any word or every word. Empty when nothing is left to match."""
    return (" & " if every_word else " | ").join(
        f"'{lexeme}'" for lexeme in dict.fromkeys(lexemes(text))
    )


def is_cyrillic(text: str) -> bool:
    return len(_CYRILLIC.findall(text)) * 2 > sum(c.isalpha() for c in text)
