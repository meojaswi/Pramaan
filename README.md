# Pramaan

An agentic AI fact checker, built as a final-year project. The goal: submit a news
article link or an image of text, and get a report with a verdict per claim
(`SUPPORTED`, `REFUTED` or `UNVERIFIABLE`), each backed by cited web evidence.

> **Status:** early development. Today it checks **one claim at a time** from the
> command line. The agent loop, voting, API, queue, database and web UI are not built yet.

## System design

The target design for v1:

![System design](System%20Design%20v1..png)

## What works today

- Web search with two backends: Tavily and SearXNG
- Page reader for HTML and PDF pages
- Single-pass claim verifier with structured output
- Citation check: a `SUPPORTED` or `REFUTED` verdict without a quote found in the
  evidence is downgraded to `UNVERIFIABLE`
- Retries with backoff on rate limits and server errors, and a log of LLM calls
- Evaluation on FEVER against a no-search LLM baseline

## Setup

You need [uv](https://docs.astral.sh/uv/), a [Groq](https://console.groq.com/) API key
and a [Tavily](https://tavily.com/) API key. Docker is needed only for SearXNG.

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
| `SEARCH_BACKEND` | `tavily` (default) or `searxng` |
| `VERIFY_MODEL` | Model used for verdicts |
| `SEARXNG_URL`, `SEARXNG_SECRET` | Needed for the SearXNG backend |

To use SearXNG:

```bash
docker compose up -d searxng
```

## Usage

Check a claim:

```bash
uv run python -m app.verify "Mount Everest is located in Bhutan."
```

Run the evaluation on 30 FEVER claims:

```bash
uv run python -m app.eval.run_eval 30
```

The dataset is downloaded on the first run. Results are saved in `eval_results/`, and a
rerun skips finished claims, so an interrupted run can be resumed.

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
| Agent loop with tools (LangGraph) | Next |
| Source credibility, claim extraction, voting, report | Planned |
| Database, API, Kafka, workers, resume and failure handling | Planned |
| Image input, web UI, human review, Docker | Planned |
| Full evaluation | Planned |

## What not to expect

- Not the final word. Read the cited sources before relying on a verdict.
- No detection of edited or out-of-context images, and no video or audio.
- English only in v1. Hindi support is planned for v2.
- Not a production service. It is a student project on free API tiers.
