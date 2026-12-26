"""How long exact search takes in a large workspace. Synthetic passages, random vectors.

uv run python evals/latency.py --passages 20000
"""

import argparse
import asyncio
import statistics
import time
import uuid

import structlog
from sqlalchemy import text

from citewell import retrieval
from citewell.config import Settings
from citewell.embeddings import HashingEmbedder
from common import corpus

# "i + n > 0" is always true. It makes PostgreSQL draw new random values for every row.
# Words are drawn from 5,000 lexemes, squared so that some are common, as in real text.
_FILL = text("""
INSERT INTO chunks (id, document_id, ordinal, heading_path, text, content_hash, search,
                    embedding, embedding_model)
SELECT gen_random_uuid(), :document, n, ARRAY['Section'], repeat('word ', 100), md5(n::text),
       (SELECT string_agg('w' || floor(5000 * random() ^ 2), ' ')
          FROM generate_series(1, 80) AS i WHERE i + n > 0)::tsvector,
       (SELECT array_agg(random() - 0.5) FROM generate_series(1, 384) AS i WHERE i + n > 0)::vector,
       :model
  FROM generate_series(1, :count) AS n
""")


async def main(count: int, repeat: int) -> None:
    async with corpus(Settings(embedder="hashing")) as data:
        document = uuid.uuid4()
        async with data.sessions.begin() as session:
            await session.execute(
                text(
                    "INSERT INTO documents (id, workspace_id, name, visibility, latest_version, "
                    "indexed_version) VALUES (:id, :workspace, 'big', 'workspace', 1, 1)"
                ),
                {"id": document, "workspace": data.principal.workspace_id},
            )
            values = {"document": document, "model": HashingEmbedder.name, "count": count}
            await session.execute(_FILL, values)
        async with data.sessions.begin() as session:
            await session.execute(text("ANALYZE"))
        question = "w1 w70 w900 w2500 w4000 annual leave"
        vector = data.embedder.embed_query(question)
        for mode in ("text", "vector", "hybrid"):
            times: list[float] = []
            for _ in range(repeat + 3):
                async with data.sessions() as session:
                    started = time.perf_counter()
                    await retrieval.search(
                        session,
                        data.principal,
                        question,
                        vector,
                        data.embedder.name,
                        data.settings,
                        mode=mode,
                    )
                    times.append((time.perf_counter() - started) * 1000)
            warm = sorted(times[3:])
            p95 = warm[round(0.95 * (len(warm) - 1))]
            print(
                f"{count + data.passages:,} passages, {mode}: "
                f"median {statistics.median(warm):.0f} ms, p95 {p95:.0f} ms"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passages", type=int, default=20_000)
    parser.add_argument("--repeat", type=int, default=40)
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(40))
    args = parser.parse_args()
    asyncio.run(main(args.passages, args.repeat))
