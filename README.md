# Pramaan

An agentic AI fact checker, built as a final-year project. The goal: submit a news
article link or an image of text, and get a report with a verdict per claim
(`SUPPORTED`, `REFUTED` or `UNVERIFIABLE`), each backed by cited web evidence.

> **Status:** early development. Today it checks **one claim at a time** from the
> command line with a single-pass verifier or a tool-using research agent.
> It can also extract standalone claims from an article.

## System design

The target design for v1:

![System design](System%20Design%20v1..png)

## What works today

- Web search with two backends: Tavily and SearXNG
- Optional Google Fact Check lookup for finding published claim reviews
- Page reader for HTML and PDF pages
- Semantic passage retrieval: the agent sees the parts of a page closest to the claim
- Single-pass claim verifier with structured output
- Citation check: a `SUPPORTED` or `REFUTED` verdict without a quote found in the
  evidence is downgraded to `UNVERIFIABLE`
- Retries with backoff on rate limits and server errors, and a log of LLM calls
- Evaluation on FEVER against a no-search LLM baseline

## Setup

You need [uv](https://docs.astral.sh/uv/), a [Groq](https://console.groq.com/) API key
and a [Tavily](https://tavily.com/) API key. Docker runs the local infrastructure, including SearXNG, PostgreSQL, and Kafka.

```bash
git clone https://github.com/meojaswi/Pramaan.git
cd Pramaan
uv sync
cp .env.example .env
```

Then fill in `.env`:

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Required |
| `TAVILY_API_KEY` | Needed for the Tavily backend |
| `GOOGLE_FACT_CHECK_API_KEY` | Optional. Enables lookup of published claim reviews before web search |
| `SEARCH_BACKEND` | `tavily` (default) or `searxng` |
| `GROQ_MODEL` | Model used for claim extraction, with strict structured output support |
| `VERIFY_MODEL` | Model used for verdicts |
| `SEARXNG_URL`, `SEARXNG_SECRET` | Needed for the SearXNG backend |

For the optional lookup, enable the [Fact Check Tools API](https://console.cloud.google.com/apis/library/factchecktools.googleapis.com)
in your Google Cloud project and add its API key to `.env`. The agent reads relevant
publisher pages for evidence and uses web search when the lookup is unavailable
or returns no matches.

To use SearXNG:

```bash
docker compose up -d searxng
```

### PostgreSQL schema

Set `POSTGRES_USER`, `POSTGRES_PASSWORD`, and `POSTGRES_DB` in `.env`.
This command starts PostgreSQL 16 and runs the Alembic migrations once.

```bash
docker compose run --build --rm migrate
```

Database files are stored in the `pgdata` volume. Compose services connect to
`postgres:5432`. To run Alembic from your laptop, set `DATABASE_URL` in `.env`
to the database at `localhost:5432` and run `uv run alembic upgrade head`.
If port 5432 is already in use, change `POSTGRES_HOST_PORT` and use the same
port in your laptop's `DATABASE_URL`.

### Submit and poll through the API

```bash
docker compose up -d --build api
```

Open the interactive API docs at `http://localhost:8000/docs` or submit a URL
or image with `curl`.

```bash
curl -i -H 'Content-Type: application/json' \
  -d '{"url":"https://example.com/news?utm_source=email"}' http://localhost:8000/articles
curl -F 'image=@screenshot.png' http://localhost:8000/articles
curl http://localhost:8000/articles/ARTICLE_ID
```

`POST /articles` returns HTTP 202 with the article ID, its current status, and
a `Location` header for polling. URLs differing only by `utm_` parameters or
the fragment share an ID, as do uploads with identical bytes. Uploads accept a
PNG, JPEG, or WebP image up to 10 MiB.

`GET /articles/{id}` returns the saved status, claims, votes, verdicts, and
summary as they become available. Submissions start in `QUEUED` and stay there
until a worker processes them.

Set `TEST_DATABASE_URL` to a development PostgreSQL database and run
`uv run python -m pytest tests/test_articles_api.py` to run the API tests with database
integration. The tests create and remove their own temporary schemas.

### Send submissions to Kafka

```bash
docker compose up -d --build api relay
docker compose logs -f relay
```

Compose creates `articles`, `articles.retry`, and `articles.dlq`. The relay
publishes pending submissions to `articles` using the article hash as the
message key. It marks an outbox row published after Kafka acknowledges it.
If the relay stops between acknowledgment and the database commit, it sends
that event again with the same `event_id` when it restarts.

Read the queued messages and their keys from Kafka.

```bash
docker compose exec kafka /opt/kafka/bin/kafka-console-consumer.sh --bootstrap-server kafka:9092 --topic articles --from-beginning --property print.key=true
```

### Process articles with a worker

Set `GROQ_API_KEY` and the credentials for your search backend in `.env`.

```bash
docker compose up -d --build api relay worker
docker compose logs -f worker
```

Submit a URL and poll the returned article ID. It moves from `QUEUED` to
`VERIFYING` when a worker takes a 30-minute lease. When the report, claims,
votes, and verdicts are durable in PostgreSQL, the state becomes `DONE` and
the worker commits the Kafka offset. A redelivery of a completed article
uses the existing report.

At this stage, a failed URL check is shown as `FAILED`. Its partition pauses
at the uncommitted message and a worker restart can retry it. Image jobs
remain `QUEUED` and pause their partition until image processing is available.

## Usage

Check an article and print a JSON report.

```bash
uv run python -m app.check "https://global.jaxa.jp/press/2024/01/20240120-1_e.html"
```

The report includes verdict counts, a summary, source highlights, and each
claim's verdict, confidence, and citations.

Check a claim:

```bash
uv run python -m app.verify "Mount Everest is located in Bhutan."
```

Check a claim with the research agent and see its tool trace:

```bash
uv run python -m app.agent "NASA confirmed the Earth will go dark for six days."
```

Check a claim with independent votes and early stopping.

```bash
uv run python -m app.voting "Mount Everest is located in Bhutan."
```

Two passes run in parallel with different research directions. A disagreement
or failed pass triggers a third check. Each vote has its own rationale and
citations. The result reports vote agreement and the reason for review, if any.

Extract factual claims from an article URL.

```bash
uv run python -m app.extract "https://www.isro.gov.in/ISRO_EN/Aditya_L1_Mission_Completion_of_First_Halo_Orbit.html"
```

Use `-` in place of the URL to read text from standard input. The JSON includes a
claim ID, the source quote, and zero-based, end-exclusive offsets into the cleaned
article text. Longer articles are processed in sections with earlier text available
for context. A final screening call removes non-factual candidates. A quote that
cannot be located has `null` offsets.

Run the evaluation on 30 FEVER claims:

```bash
uv run python -m app.eval.run_eval 30
```

The dataset is downloaded on the first run. Results are saved in `eval_results/`, and a
rerun skips finished claims, so an interrupted run can be resumed.

Run the full voting agent on the 50-claim development sample.

```bash
uv run python -m app.eval.run_eval 50 --system full_agent
```

Repeat `--system` to compare it with `llm_only` and `verifier_new_prompt` on
the same claims. The full-agent results are saved to `eval_results/full_agent.jsonl`.
The benchmark pauses at Groq's daily quota and resumes with the same command.

Compare one agent pass with and without passage retrieval on the same claims. The
table includes the mean tokens per claim.

```bash
uv run python -m app.eval.run_eval 50 --system agent_page_start --system agent_passages
```

## Passage retrieval

When the agent reads a page, [app/passages.py](app/passages.py) splits it into
overlapping chunks of up to 480 characters and embeds them on the CPU with
`BAAI/bge-small-en-v1.5`. The three chunks with the highest cosine similarity to
the claim become the evidence, minus any that score more than 0.08 below the best.
If no chunk reaches 0.5, or the model cannot be loaded, the agent gets the first
1,500 characters of the page. Embeddings are cached in memory for recent pages.

The model (about 130 MB) is downloaded on first use. The Docker image includes it.
See which passages are picked for a claim:

```bash
uv run python -m app.passages "Duff McKagan was born on a plane." https://en.wikipedia.org/wiki/Duff_McKagan
```

## Source credibility

The research agent scores each evidence item from 0 to 1. The score combines a
curated domain reputation (85%), publication recency (5%), and corroboration
from distinct publishers (10%). Missing dates receive a neutral recency value.
The starter scores are heuristics. The verdict still depends on what the cited
text establishes about the claim.

The agent uses an additional structured model call to look for corroboration
when it has evidence from at least two publishers. If that call fails, domain
reputation and recency still supply a score. The CLI displays the score next to
each cited source.

## Evaluation

FEVER, 29 of 30 sampled claims (one failed with an invalid model response), model
`openai/gpt-oss-20b`:

| System | Accuracy | Macro-F1 |
|---|---|---|
| LLM only, no search | 0.66 | 0.57 |
| Single-pass verifier with web search | 0.62 | 0.58 |

The sample is too small to say that either system is better. Both do poorly on
`UNVERIFIABLE` claims. The model may also already know some FEVER answers, which would
favour the no-search baseline.

## Roadmap

| Stage | Status |
|---|---|
| Search, page reader, single-pass verifier, retries | Done |
| Baseline and evaluation harness | In progress |
| Handwritten agent loop with web search, page reading, Wikipedia, and optional Google Fact Check lookup | Done |
| Semantic passage retrieval | Built, evaluation in progress |
| Source credibility scoring for agent evidence | Done |
| Claim extraction with quote highlights | Done |
| Voting with early stopping | Done |
| End-to-end article report | Done |
| Database, API, Kafka, workers, resume and failure handling | Planned |
| Image input, web UI, human review, Docker | Planned |
| Full evaluation | Planned |

## What not to expect

- Not the final word. Read the cited sources before relying on a verdict.
- No detection of edited or out-of-context images, and no video or audio.
- English only in v1. Hindi support is planned for v2.
- Not a production service. It is a student project on free API tiers.
