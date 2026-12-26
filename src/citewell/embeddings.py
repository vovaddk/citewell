"""Embedding models behind one small interface."""

import hashlib
import importlib
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from citewell.config import Settings
from citewell.models import EMBEDDING_DIM
from citewell.textnorm import lexemes

type Vector = list[float]


class Embedder(Protocol):
    """``name`` is stored with every vector: vectors of different models never mix in a search."""

    @property
    def name(self) -> str: ...

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...


class HashingEmbedder:
    """Word overlap squeezed into a vector. Deterministic, needs no download, knows no meaning.

    It exists so that tests, CI and the offline demo exercise the vector path. It cannot match
    synonyms or a question in one language with a document in another.
    """

    name = "hashing-v1"

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> Vector:
        vector = [0.0] * EMBEDDING_DIM
        for lexeme in lexemes(text):
            padded = f"^{lexeme}$"
            features = [lexeme] + [padded[i : i + 3] for i in range(len(padded) - 2)]
            for position, feature in enumerate(features):
                digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
                sign = 1.0 if digest[4] & 1 else -1.0
                weight = 1.0 if position == 0 else 0.5 / math.sqrt(len(features))
                vector[int.from_bytes(digest[:4], "big") % EMBEDDING_DIM] += sign * weight
        norm = math.sqrt(sum(v * v for v in vector))
        # Cosine distance is undefined for a zero vector, so text without words gets a fixed one.
        return [v / norm for v in vector] if norm else [1.0] + [0.0] * (EMBEDDING_DIM - 1)


class E5Embedder:
    """intfloat/multilingual-e5-small (MIT) on ONNX Runtime, CPU only."""

    name = "multilingual-e5-small-int8"
    _MAX_TOKENS = 512
    _BATCH = 16

    def __init__(self, model_dir: Path, threads: int) -> None:
        model, tokenizer = model_dir / "model.onnx", model_dir / "tokenizer.json"
        if not (model.is_file() and tokenizer.is_file()):
            raise RuntimeError(
                f"No embedding model in {model_dir}. Run 'citewell download-model', or set "
                "CITEWELL_EMBEDDER=hashing for the offline stand-in."
            )
        try:
            # Optional and untyped, hence not a plain import.
            ort: Any = importlib.import_module("onnxruntime")
            tokenizers: Any = importlib.import_module("tokenizers")
        except ImportError as error:
            raise RuntimeError("Install the model runtime: uv sync --extra embeddings") from error
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            str(model), options, providers=["CPUExecutionProvider"]
        )
        self._inputs: set[str] = {i.name for i in self._session.get_inputs()}
        spec = tokenizers.Tokenizer.from_file(str(tokenizer))
        spec.truncation = tokenizers.Truncation(max_length=self._MAX_TOKENS)
        spec.padding = tokenizers.Padding(pad_id=1, pad_token="<pad>")  # noqa: S106 - no secret
        self._tokenizer = spec.compile()  # immutable, so threads can share it

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        vectors: list[Vector] = []
        for start in range(0, len(texts), self._BATCH):
            vectors += self._embed([f"passage: {t}" for t in texts[start : start + self._BATCH]])
        return vectors

    def embed_query(self, text: str) -> Vector:
        return self._embed([f"query: {text}"])[0]

    def _embed(self, texts: list[str]) -> list[Vector]:
        encoded: Any = self._tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden: Any = self._session.run(
            None, {k: v for k, v in feeds.items() if k in self._inputs}
        )[0]
        weights = mask[..., None].astype(np.float32)
        mean: Any = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
        unit: Any = mean / (mean * mean).sum(axis=1, keepdims=True) ** 0.5
        return unit.astype(np.float32).tolist()


def make_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "hashing":
        return HashingEmbedder()
    return E5Embedder(settings.model_dir, settings.embed_threads)
