import math
from pathlib import Path

import pytest

from citewell.embeddings import E5Embedder, Embedder, HashingEmbedder, Vector

MODEL = Path(__file__).parents[2] / "models" / "multilingual-e5-small"


def similarity(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def check_shape(embedder: Embedder) -> None:
    vectors = embedder.embed_passages(["One.", "Два слова.", "", "word " * 2_000])
    assert [len(v) for v in vectors] == [384] * 4
    assert all(math.isclose(similarity(v, v), 1, abs_tol=1e-4) for v in vectors)


def test_hashing_vectors_are_unit_length_and_stable() -> None:
    embedder = HashingEmbedder()
    check_shape(embedder)
    assert embedder.embed_query("Кіт") == embedder.embed_passages(["кіт"])[0]


def test_a_missing_model_is_explained(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="download-model"):
        E5Embedder(tmp_path, threads=1)


@pytest.mark.model
@pytest.mark.skipif(not MODEL.is_dir(), reason="run 'citewell download-model' first")
def test_the_model_knows_meaning_across_languages() -> None:
    embedder = E5Embedder(MODEL, threads=2)
    check_shape(embedder)
    leave, dust = embedder.embed_passages(
        ["Employees get 24 days of paid leave.", "The dust sensor must be replaced."]
    )
    question = embedder.embed_query("Скільки днів відпустки має працівник?")
    assert similarity(question, leave) > similarity(question, dust)
    # A long neighbour in the batch adds padding, which must not change a vector much.
    alone = embedder.embed_passages(["Short text."])[0]
    padded = embedder.embed_passages(["Short text.", "word " * 400])[0]
    assert similarity(alone, padded) > 0.98
