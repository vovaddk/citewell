"""Grade real answers against the labelled questions. This calls the Claude API and costs money.

uv run python evals/answers.py                    # only prints an estimate
uv run python evals/answers.py --run              # asks Claude, stops at --max-usd
uv run python evals/answers.py --run --stub       # free: the offline stand-in, to test this script

Grading is mechanical, with no second model involved:
- answerable: the answer matches the expected pattern and cites the labelled passage;
- unanswerable: the service did not show an answer.
"""

import argparse
import asyncio
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, get_args

import structlog
from anthropic import AsyncAnthropic

from citewell import retrieval
from citewell.answering import SYSTEM, Answerer, Record
from citewell.config import Settings
from citewell.models import AnswerStatus
from citewell.pricing import Usage, cost_usd
from citewell.retrieval import Hit
from citewell.stub import stub_client
from common import (
    ROOT,
    Case,
    Corpus,
    corpus,
    load_cases,
)

type EmbedderName = Literal["hashing", "e5"]

# Assumptions of the estimate, on the high side. Thinking is billed as output.
CHARS_PER_TOKEN = 2.0
OUTPUT_TOKENS = 800
OVERHEAD_TOKENS = 600


@dataclass(frozen=True, slots=True)
class Grade:
    case: Case
    record: Record
    retrieved: bool  # the labelled passage was among those sent
    correct: bool
    cited: bool


async def find(data: Corpus, case: Case) -> list[Hit]:
    vector = data.embedder.embed_query(case.question)
    async with data.sessions() as session:
        return await retrieval.search(
            session, data.principal, case.question, vector, data.embedder.name, data.settings
        )


def grade(case: Case, hits: list[Hit], record: Record) -> Grade:
    shown = record.status in {AnswerStatus.ANSWERED, AnswerStatus.TRUNCATED}
    if not case.evidence:
        abstained = record.status in {
            AnswerStatus.NOT_FOUND,
            AnswerStatus.UNSUPPORTED,
            AnswerStatus.REFUSED,
        }
        return Grade(case, record, retrieved=True, correct=abstained, cited=True)
    labelled = {
        hit.chunk_id
        for hit in hits
        if any(hit.document == e.document and e.text in hit.text for e in case.evidence)
    }
    return Grade(
        case,
        record,
        retrieved=bool(labelled),
        correct=shown and all(re.search(p, record.text, re.IGNORECASE) for p in case.expect),
        cited=any(c.chunk_id in labelled for c in record.citations),
    )


def estimate(settings: Settings, questions: list[tuple[Case, list[Hit]]]) -> Decimal | None:
    usage: list[Usage] = []
    for case, hits in questions:
        chars = len(SYSTEM) + len(case.question)
        chars += sum(len(h.text) + len(h.document) + sum(map(len, h.heading_path)) for h in hits)
        tokens = round(chars / CHARS_PER_TOKEN) + OVERHEAD_TOKENS
        usage.append(Usage(settings.model, tokens, OUTPUT_TOKENS, 0, 0))
    return cost_usd(usage)


def report(grades: list[Grade]) -> str:
    groups: dict[str, list[Grade]] = defaultdict(list)
    for item in grades:
        groups[item.case.kind].append(item)
    lines = [
        "| Questions | n | passage retrieved | correct | right passage cited |",
        "| --- | --- | --- | --- | --- |",
    ]
    for kind, items in groups.items():
        labelled = [i for i in items if i.case.evidence]
        correct = sum(i.correct for i in items)
        retrieved = (
            f"{sum(i.retrieved for i in labelled)} of {len(labelled)}" if labelled else "n/a"
        )
        cited = f"{sum(i.cited for i in labelled)} of {len(labelled)}" if labelled else "n/a"
        lines.append(f"| {kind} | {len(items)} | {retrieved} | {correct} | {cited} |")
    return "\n".join(lines)


async def main(embedder: EmbedderName, *, run: bool, stub: bool, max_usd: Decimal) -> None:
    settings = Settings(embedder=embedder)
    async with corpus(settings) as data:
        questions = [(case, await find(data, case)) for case in load_cases()]
        expected = estimate(settings, questions)
        print(f"{len(questions)} questions for {settings.model}, effort {settings.effort}.")
        print(f"Estimate, on the high side: ${expected or 0:.2f}. Hard stop at ${max_usd}.")
        if not run:
            print("Nothing was sent. Add --run to ask Claude.")
            return
        client = stub_client() if stub else AsyncAnthropic(timeout=settings.answer_timeout_s)
        answerer = Answerer(client, data.sessions, data.settings)
        grades: list[Grade] = []
        spent = Decimal(0)
        for case, hits in questions:
            if spent >= max_usd:
                print(f"Stopped after {len(grades)} questions: ${spent:.2f} spent.")
                break
            record = Record()
            async for _ in answerer.answer(data.principal, case.question, hits, record):
                pass
            if record.status is AnswerStatus.ERROR:
                sys.exit(f"Question {case.id} failed: {record.detail}")
            spent += record.cost or 0
            grades.append(grade(case, hits, record))
        text = report(grades)
        print(f"\n{text}\n\nCost ${spent:.4f}")
        if stub:
            print("These are results of the offline stand-in. They say nothing about Claude.")
            return
        output = [
            {
                "id": g.case.id,
                "status": g.record.status,
                "answer": g.record.text,
                "model": g.record.model,
                "retrieved": g.retrieved,
                "correct": g.correct,
                "cited": g.cited,
                "rejected_citations": g.record.rejected,
                "cost_usd": str(g.record.cost),
            }
            for g in grades
        ]
        folder = ROOT / "evals" / "results"
        folder.mkdir(exist_ok=True)
        (folder / f"answers-{settings.model}.json").write_text(
            json.dumps(output, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--embedder", choices=get_args(EmbedderName.__value__), default="e5")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--stub", action="store_true")
    parser.add_argument("--max-usd", type=Decimal, default=Decimal(3))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(40))
    asyncio.run(main(args.embedder, run=args.run, stub=args.stub, max_usd=args.max_usd))
