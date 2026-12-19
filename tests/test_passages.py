from datetime import date

import numpy as np
import pytest

from app import passages
from app.calllog import record_calls

FILLER = "The committee met again and discussed several unrelated matters at length. "
FACT = "The Aditya-L1 spacecraft entered its halo orbit on 6 January 2024. "
CLAIM = "Aditya-L1 entered its halo orbit in January 2024."


@pytest.fixture
def embeddings(monkeypatch):
    """Two-dimensional stand-in for the model: text about the halo orbit scores 1, the rest 0."""
    calls = []

    def embed(texts):
        calls.append(list(texts))
        return np.array([[1.0, 0.0] if "halo orbit" in text else [0.0, 1.0] for text in texts])

    passages._page_vectors.cache_clear()
    monkeypatch.setattr(passages, "_embed", embed)
    yield calls
    passages._page_vectors.cache_clear()


@pytest.mark.parametrize("text", [FILLER * 40, "word " * 900, "x" * 2000, "Short page."])
def test_chunks_are_bounded_and_cover_the_text(text):
    spans = passages.chunk_spans(text)

    assert all(0 < end - start <= passages.CHUNK_CHARS for start, end in spans)
    covered = {i for start, end in spans for i in range(start, end)}
    assert all(i in covered for i, char in enumerate(text) if not char.isspace())


def test_neighbouring_chunks_share_a_sentence():
    spans = passages.chunk_spans(FILLER * 40)

    assert all(second[0] < first[1] for first, second in zip(spans, spans[1:]))


def test_finds_a_fact_beyond_the_start_of_the_page(embeddings):
    page = FILLER * 40 + FACT + FILLER * 40

    best = passages.top_passages(CLAIM, page, k=3)[0]

    assert best.score == 1.0
    assert FACT.strip() in best.text
    assert best.text == page[best.start:best.end]
    text = passages.relevant_text(CLAIM, page, 1500)
    assert FACT.strip() in text
    assert len(text) < 1500                         # the weaker passages were dropped


def test_page_is_embedded_once_for_several_claims(embeddings):
    page = FILLER * 40 + FACT

    passages.top_passages(CLAIM, page)
    passages.top_passages("Another claim about the halo orbit.", page)

    assert sum(len(texts) > 1 for texts in embeddings) == 1


def test_start_of_page_is_used_when_nothing_matches(embeddings):
    page = FILLER * 40

    assert passages.relevant_text(CLAIM, page, 1500) == page[:1500]


def test_start_of_page_is_used_when_the_model_is_unavailable(monkeypatch):
    def fail(_texts):
        raise OSError("model download failed")

    passages._page_vectors.cache_clear()
    monkeypatch.setattr(passages, "_embed", fail)

    assert passages.relevant_text(CLAIM, FILLER * 40, 1500) == (FILLER * 40)[:1500]


def test_blank_page_has_no_passages(embeddings):
    assert passages.top_passages(CLAIM, " \n ") == []


@pytest.fixture
def agent_module(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    from app import agent
    from app.tools.reader import Page

    page = Page("https://example.org/a", FILLER * 40 + FACT, date(2024, 1, 7))
    monkeypatch.setattr(agent, "fetch_page", lambda _url: page)
    return agent


def test_read_page_replaces_a_longer_search_snippet(agent_module, embeddings):
    agent = agent_module.Agent(CLAIM)
    snippet = "Search snippet. " * 90
    agent._add("https://example.org/a", "Title", snippet)

    result = agent.read_page("https://example.org/a")
    agent._add("https://example.org/a", "Title", snippet)       # the same page found by a later search

    [item] = agent.evidence
    assert item.id == "E1"
    assert FACT.strip() in item.text and FACT.strip() in result
    assert len(item.text) < len(snippet)


def test_without_a_claim_read_page_keeps_the_start_of_the_page(agent_module, embeddings):
    agent = agent_module.Agent()

    agent.read_page("https://example.org/a")

    assert agent.evidence[0].text == (FILLER * 40 + FACT)[:agent_module.MAX_CHARS]
    assert embeddings == []


def test_voting_threads_report_calls_to_the_caller(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    from app import calllog, voting
    from app.schemas import SampleVerdict

    def verify(_claim, **_options):
        calllog.log_call("llm", "model", 0.0, "ok", tokens_in=90, tokens_out=10)
        return SampleVerdict(verdict="UNVERIFIABLE", reasoning="None", citations=[]), None

    monkeypatch.setattr(calllog, "LOG_FILE", tmp_path / "logs" / "calls.jsonl")
    monkeypatch.setattr(voting, "agent_verify", verify)

    with record_calls() as calls:
        voting.verify_claim("A claim.")

    assert sum(call["tokens_in"] + call["tokens_out"] for call in calls) == 200
