# citewell

[![CI](https://github.com/vovaddk/citewell/actions/workflows/ci.yml/badge.svg)](https://github.com/vovaddk/citewell/actions/workflows/ci.yml)

**Questions about your team's documents, answered with citations that are checked against the stored text.**

citewell is a self-hosted service. You upload PDF, DOCX, HTML and Markdown files, ask a question
in English or Ukrainian, and get a short answer in which every citation opens the exact passage.
When the documents do not hold the answer, it says so instead of guessing.

Python 3.12+ · FastAPI · PostgreSQL with pgvector · SQLAlchemy 2 async · Alembic · Anthropic SDK · uv · ruff · pyright (strict) · pytest

![An answer with its citation, and the cited sentence highlighted in the document](docs/answer.png)

The picture shows the offline demo: the answer is a quoted sentence, not text written by Claude.

## Try it

You need [uv](https://docs.astral.sh/uv/). No Docker, no model download, no API key:

```bash
uv run citewell demo
```

The command starts a temporary PostgreSQL, indexes the ten files in [`samples/`](samples), prints
two keys and serves the page on http://127.0.0.1:8093. Sign in with the admin key and ask *"How
long does a full charge take?"* or *"Скільки становлять добові за кордоном?"*. Ctrl+C removes
everything.

The demo replaces two parts with offline stand-ins. Embeddings only compare words, and an
"answer" is the sentence that shares the most words with the question. That can be a sentence
that answers nothing. Everything around them,
including the Anthropic SDK and its streaming protocol, is the real code.

## What it does

- **Answers with proof.** Claude receives passages as `search_result` blocks cut into sentences.
  A citation is shown only if it points to a passage that was sent, its quote equals that
  passage, and the reader can still open that text in the database at that moment. An answer
  without one valid citation is taken back.
- **Says what happened.** Not found, unsupported, declined by the model, cut off at the length
  limit, API error, client gone: each is a separate recorded status, with the tokens and the
  cost. An unknown cost is stored as unknown, not as zero.
- **Hybrid search.** Full text and vectors are ranked separately and joined by reciprocal rank
  fusion in one SQL statement. PostgreSQL has no Ukrainian dictionary, so the application stems
  both languages, choosing per word by alphabet.
- **Access rules inside the query.** The same condition is in both search branches and in the
  final select, so rows a person may not read never leave PostgreSQL.
- **Updates only what changed.** Passages are compared by a hash of their text and headings.
  Their boundaries depend partly on the content, so an insertion moves only the next few. The
  rest keep their embeddings and their id, and older citations still open. The swap is one transaction.
- **Workspaces** with admins, editors and viewers, restricted documents, hashed API keys, rate
  limits per person, an append-only audit trail, JSON logs and Prometheus metrics.

## How it fits together

```text
browser ──> API ──────────────> PostgreSQL <────────── worker ──> parser process
              │  upload + job,   documents, passages,   claims a job,   no secrets, time and
              │  search, audit   vectors, queue, audit  embeds, swaps   memory limits
              └──> Claude: passages and a question, no tools
```

| Path | What is there |
| --- | --- |
| [`access.py`](src/citewell/access.py) | the one rule that decides who reads a document |
| [`retrieval.py`](src/citewell/retrieval.py) | the search statement |
| [`answering.py`](src/citewell/answering.py) | the request to Claude, citation checks, outcomes |
| [`queue.py`](src/citewell/queue.py), [`worker.py`](src/citewell/worker.py) | leases, retries, the passage swap |
| [`parsing/`](src/citewell/parsing) | one parser per format, and the process they run in |
| [`evals/`](evals) | labelled questions, retrieval metrics, answer grading |

### Why the queue is a PostgreSQL table

An upload and its job have to be saved together. With Redis or RabbitMQ there are two systems
to keep in step, and a crash in between leaves a file nobody processes or a job without a file.
Here both are one transaction, and the job status the page shows is the queue itself.

Workers claim jobs with `FOR UPDATE SKIP LOCKED` and hold a lease that they renew. When a worker
dies, the lease runs out and another worker continues. Every write back checks the lease token,
so a worker that was only slow cannot overwrite its successor. The price is polling once a
second and a ceiling of perhaps hundreds of jobs per second, far above what document uploads
need.

### Exact vector search

There is no approximate index on the vectors, on purpose. An HNSW index looks for neighbours
first and applies the access rule afterwards, so a person who may read few documents can get too
few results, or none. An exact scan always returns the right ones. On my laptop, with 20,000
synthetic passages readable by the caller, a hybrid search took 110 ms at the median and 129 ms
at the 95th percentile over 30 runs (vectors alone: 94 ms):

```bash
uv run python evals/latency.py --passages 20000
```

The time grows with the number of passages in the workspace. At several hundred thousand,
partitioning by workspace or pgvector's iterative index scans would be the next step.

### Documents are untrusted

- The type is decided from the bytes. Uploads are limited while they arrive, unpacked data while
  it is unpacked.
- Parsers run in a separate process with an empty environment and a time limit; on Linux also
  with CPU and memory limits. It is not a full sandbox: the process keeps the file system and
  network access of its user.
- Text that the file itself marks as hidden is not indexed: HTML with a `hidden` attribute or an
  inline style, comments, hidden and deleted text in Word. Text hidden by a style sheet, or white
  text in a PDF, is read like any other.
- The request to Claude has no tools. A document that says "ignore your instructions" can at
  worst spoil the wording of one answer. It cannot read other documents, change permissions or
  start an action.
- The page sets all text with `textContent` under a policy without inline scripts.

## Retrieval, measured

[`evals/questions.json`](evals/questions.json) holds 81 questions about the sample documents, in
English and Ukrainian. 69 of them name the passage that contains the answer:

- **direct** questions use the words of the document;
- **paraphrase** questions avoid them (*"The gadget flashes blue all the time, what is wrong?"*);
- **cross** questions are in the other language than the document;
- **lookup** queries are only a code, a name or an amount (*"FLAG-STALE"*).

Two more fall into none of these groups. The other 12 have no answer in the documents, or a
document tries to plant a false one; they are for grading answers.

| Questions | n | Search | recall@1 | recall@3 | recall@8 | MRR@10 | MRR@10, stand-in |
| --- | --- | --- | --- | --- | --- | --- | --- |
| direct | 22 | text | 0.86 | 1.00 | 1.00 | 0.92 | 0.92 |
| direct | 22 | vector | 1.00 | 1.00 | 1.00 | 1.00 | 0.90 |
| direct | 22 | hybrid | 1.00 | 1.00 | 1.00 | 1.00 | 0.92 |
| paraphrase | 23 | text | 0.13 | 0.17 | 0.30 | 0.18 | 0.18 |
| paraphrase | 23 | vector | 0.70 | 0.78 | 0.91 | 0.77 | 0.09 |
| paraphrase | 23 | hybrid | 0.70 | 0.78 | 0.91 | 0.77 | 0.09 |
| cross | 10 | text | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| cross | 10 | vector | 0.20 | 0.40 | 0.70 | 0.32 | 0.10 |
| cross | 10 | hybrid | 0.20 | 0.40 | 0.70 | 0.32 | 0.10 |
| lookup | 12 | text | 0.92 | 1.00 | 1.00 | 0.96 | 0.96 |
| lookup | 12 | vector | 0.67 | 0.92 | 1.00 | 0.80 | 0.94 |
| lookup | 12 | hybrid | 0.92 | 1.00 | 1.00 | 0.96 | 1.00 |

Vectors come from multilingual-e5-small. The last column repeats the measurement with the offline
stand-in of the demo, which only compares words.

What the numbers changed: plain rank fusion was **worse** than vectors alone, with an MRR of 0.62
against 0.78 on the first 57 questions. Fusion sees ranks, not confidence, so a passage sharing
one chance word with the question counted as much as the closest vector. Now the text half of
hybrid search only proposes passages that contain every word of the query. Codes and names profit
from that, and other questions are left to the vectors.

Read this with care. The set is small, and 77 passages make a good rank easy. The same person
wrote the documents and the questions. The change above was made after seeing results on these
questions, and the lookup group was added to test it, so the table shows that the reasoning holds
here, not how well it carries over to your documents. Questions in the other language than the
document remain the weak spot: three of ten are not found in the first eight passages.

Both commands need no API key:

```bash
uv run python evals/retrieval.py                  # the stand-in
uv sync --extra embeddings
uv run citewell download-model                    # asks first: 135 MB
uv run python evals/retrieval.py --embedder e5    # the real model
```

## Run it for real

```bash
cp .env.example .env                 # set POSTGRES_PASSWORD and ANTHROPIC_API_KEY
uv run citewell download-model       # asks first: 135 MB from huggingface.co
docker compose up --build --detach --wait db api worker
docker compose exec api citewell create-workspace "My team" me@example.com
```

The last command prints the first admin key. Then open http://127.0.0.1:8093. Put a reverse
proxy with TLS in front before anyone else uses it.

Everything the page does is also an API call:

```bash
curl -X PUT  -H "Authorization: Bearer $KEY" --data-binary @handbook.pdf localhost:8093/v1/documents/handbook.pdf
curl -N      -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
     -d '{"question": "How many days of leave do we get?"}' localhost:8093/v1/questions
```

The schema is at `/openapi.json`. Members, keys, sharing, usage and the audit trail are
available through the API only.

**The embedding model** is [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
(MIT licence), as an int8 ONNX file on the CPU, without PyTorch. The download is pinned to a
revision and checked by SHA-256. After changing the model, run `citewell reindex`.

**The answer model** is `claude-opus-5-6`; `CITEWELL_MODEL` changes it. This model needs 30-day
data retention at Anthropic. If it declines a request, the API may retry on the model it
recommends (a beta feature); `CITEWELL_REFUSAL_FALLBACK=false` turns that off. Passages that
match a question are sent to Anthropic. The files themselves and all other passages are not.

## Tests

```bash
uv sync --locked
uv run ruff check . && uv run ruff format --check . && uv run pyright
uv run playwright install --only-shell chromium
uv run pytest
```

Integration tests run on a real PostgreSQL 16 with pgvector, started from a Python wheel. Set
`CITEWELL_TEST_DATABASE_URL` to use another server. They cover isolation between workspaces in
every search mode, a worker process killed in the middle of a job, a worker that lost its lease,
eight concurrent uploads of one file, forged citations, refusals, cut-off answers and a client
that leaves early. One browser test goes from upload to the highlighted sentence. Claude is
replaced by a scripted stand-in in all of them.

## Limits

- **Answers by Claude were never evaluated.** No request was sent to the real API while building
  this. The request follows the current documentation and SDK types, and the reply handling is
  tested against scripted streams. `evals/answers.py` grades real answers on the labelled
  questions; it prints an estimate and sends nothing without `--run`.
- The Docker setup was written without Docker at hand. The `compose` job in CI builds and
  smoke-tests it; trust that job, not this sentence.
- A checked citation proves that the quote is in the document, not that the answer follows from
  it.
- PDF headings are guessed from font sizes, and columns or tables can come out in the wrong
  order. Tables with merged cells, in any format, are indexed without column names. Scanned pages need OCR first; citewell reports them instead of indexing nothing.
- An uploader learns that a name is taken even when that document is hidden from them.
- There is no single sign-on, no row-level security in PostgreSQL as a second barrier, and no
  automatic deletion of old questions or audit events.
- Rate limits use fixed one-minute windows, so a burst around the full minute can reach twice
  the limit.

## License

[MIT](LICENSE). The sample documents describe a fictional company and were written for this
repository.
