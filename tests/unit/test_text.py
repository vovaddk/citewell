import time

import pytest

from citewell.chunking import MAX_CHARS, Passage, chunk, sentence_spans
from citewell.documents import clean_name
from citewell.parsing.base import Block
from citewell.textnorm import lexemes, to_tsquery, to_tsvector


def sentences(text: str) -> list[str]:
    spans = sentence_spans(text)
    assert "".join(text[a:b] for a, b in spans) == text  # nothing lost, nothing twice
    return [text[a:b].strip() for a, b in spans]


def test_sentences_in_both_languages() -> None:
    assert sentences("One. Two? «Три!» Чотири…\nFive") == [
        "One.",
        "Two?",
        "«Три!»",
        "Чотири…",
        "Five",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Use a tool, e.g. Word, for this.",
        "Ціна 650 грн. Європа платить більше.",
        "Див. Додаток 2 і т. д.",
        "Version 2.5 is out.",
    ],
)
def test_abbreviations_do_not_end_a_sentence(text: str) -> None:
    assert sentences(text) == [text]


def test_passages_do_not_cross_headings_and_respect_the_limit() -> None:
    long = "This sentence has a few words. " * 100
    passages = chunk([Block("a", ("A",)), Block("b", ("B",)), Block(long, ("B",), 3)])
    assert [p.heading_path for p in passages[:2]] == [("A",), ("B",)]
    assert all(len(p.text) <= MAX_CHARS for p in passages)
    assert passages[-1].page_start == passages[-1].page_end == 3
    unbroken = chunk([Block("x" * 5_000)])
    assert "".join(p.text for p in unbroken) == "x" * 5_000


def test_an_edit_changes_only_its_own_passage() -> None:
    before = [Block(f"Section {i} text.", (f"H{i}",)) for i in range(5)]
    after = [*before[:2], Block("New words.", ("H2",)), *before[3:]]
    old = [p.content_hash for p in chunk(before)]
    new = [p.content_hash for p in chunk(after)]
    assert [a == b for a, b in zip(old, new, strict=True)] == [True, True, False, True, True]


def test_the_hash_covers_the_heading_but_not_the_page() -> None:
    passage = Passage("text", ("A", "B"), 1, 1)
    assert passage.content_hash == Passage("text", ("A", "B"), 7, 8).content_hash
    assert passage.content_hash != Passage("text", ("A",), 1, 1).content_hash
    assert passage.content_hash != Passage("text", ("AB",), 1, 1).content_hash


def test_word_forms_meet_in_one_lexeme() -> None:
    assert lexemes("відпустка") == lexemes("відпустки") == lexemes("відпустку")
    assert lexemes("policies") == lexemes("policy")
    assert lexemes("кур'єр") == lexemes("кур’єр") == lexemes("курʼєр")
    assert lexemes("the і та of") == []


def test_index_text_is_safe_to_build_from_any_input() -> None:
    assert to_tsvector("Cat", "cats 'quoted' \\ : & |") == "'cat':1A,2B 'quot':3B"
    assert to_tsquery("cat & 'dog' | !cat:*") == "'cat' | 'dog'"
    assert to_tsquery("the ?!") == ""


@pytest.mark.parametrize(
    "name", ["", " ", "a/b.md", "..\\x.md", "a\x00.md", "x" * 201, "a\u202efdp.md"]
)
def test_names_that_could_mislead_are_refused(name: str) -> None:
    with pytest.raises(ValueError, match="name"):
        clean_name(name)


def test_long_lines_are_cut_in_linear_time() -> None:
    line = "It works well, e.g. here. " * 40_000  # a million characters
    started = time.perf_counter()
    assert len(sentence_spans(line)) == 40_000
    assert time.perf_counter() - started < 5  # the quadratic version needed hours


def test_an_insertion_moves_only_nearby_boundaries() -> None:
    section = [
        Block(f"Paragraph {i} explains rule number {i * 7} in some detail.") for i in range(200)
    ]
    before = {p.content_hash for p in chunk(section)}
    after = [p.content_hash for p in chunk([Block("A new first paragraph."), *section])]
    assert sum(h in before for h in after) >= 0.8 * len(after)
