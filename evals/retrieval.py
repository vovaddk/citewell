"""Compare full text, vectors and their fusion on the labelled questions. Calls no API.

uv run python evals/retrieval.py                  # the word-overlap stand-in, no download
uv run python evals/retrieval.py --embedder e5    # the real model, after download-model
"""

import argparse
import asyncio
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from typing import Literal, get_args

import structlog

from citewell import retrieval
from citewell.config import Settings
from citewell.retrieval import Hit
from common import ROOT, Case, Corpus, corpus, load_cases

type EmbedderName = Literal["hashing", "e5"]
type ModeName = Literal["text", "vector", "hybrid"]

MODES: tuple[ModeName, ...] = get_args(ModeName.__value__)
CUTOFFS = (1, 3, 8)
DEPTH = 10  # MRR looks at the first ten passages


def rank_of_evidence(case: Case, hits: Sequence[Hit]) -> int | None:
    """Position of the first passage that holds a labelled evidence, counted from 1."""
    for rank, hit in enumerate(hits, start=1):
        if any(hit.document == e.document and e.text in hit.text for e in case.evidence):
            return rank
    return None


def recall_at(ranks: Sequence[int | None], k: int) -> float:
    return sum(rank is not None and rank <= k for rank in ranks) / len(ranks)


def mrr(ranks: Sequence[int | None]) -> float:
    return sum(1 / rank for rank in ranks if rank is not None and rank <= DEPTH) / len(ranks)


async def rank_all(data: Corpus, cases: Sequence[Case], mode: ModeName) -> list[int | None]:
    ranks: list[int | None] = []
    for case in cases:
        vector = data.embedder.embed_query(case.question)
        async with data.sessions() as session:
            hits = await retrieval.search(
                session,
                data.principal,
                case.question,
                vector,
                data.embedder.name,
                data.settings,
                mode=mode,
                top_k=DEPTH,
            )
        ranks.append(rank_of_evidence(case, hits))
    return ranks


def table(cases: Sequence[Case], ranks: dict[ModeName, list[int | None]]) -> str:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, case in enumerate(cases):
        if case.kind != "lookup":
            groups["questions"].append(index)
        groups[case.kind].append(index)
        groups[f"questions in {case.language}"].append(index)
    head = ["Questions", "n", "Search", *(f"recall@{k}" for k in CUTOFFS), f"MRR@{DEPTH}"]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for group, members in groups.items():
        for mode in MODES:
            chosen = [ranks[mode][i] for i in members]
            values = [*(recall_at(chosen, k) for k in CUTOFFS), mrr(chosen)]
            cells = [group, str(len(members)), mode, *(f"{value:.2f}" for value in values)]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


async def run(name: EmbedderName) -> None:
    cases = [case for case in load_cases() if case.evidence]
    async with corpus(Settings(embedder=name)) as data:
        ranks: dict[ModeName, list[int | None]] = {
            mode: await rank_all(data, cases, mode) for mode in MODES
        }
        text = table(cases, ranks)
        print(f"Embedder {data.embedder.name}, {data.passages} passages, {len(cases)} questions\n")
        print(text)
        print("\nNot found by hybrid search in the first ten passages:")
        for case, rank in zip(cases, ranks["hybrid"], strict=True):
            if rank is None:
                print(f"  {case.id} ({case.kind}, {case.language}) {case.question}")
        output = {
            "embedder": data.embedder.name,
            "passages": data.passages,
            "ranks": [
                {"id": case.id, **{mode: ranks[mode][i] for mode in MODES}}
                for i, case in enumerate(cases)
            ],
        }
    folder = ROOT / "evals" / "results"
    folder.mkdir(exist_ok=True)
    path = folder / f"retrieval-{name}"
    path.with_suffix(".md").write_text(text + "\n", encoding="utf-8", newline="\n")
    path.with_suffix(".json").write_text(
        json.dumps(output, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedder", choices=get_args(EmbedderName.__value__), default="hashing")
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(40))
    asyncio.run(run(parser.parse_args().embedder))
