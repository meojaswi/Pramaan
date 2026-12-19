from datetime import date, timedelta
from unittest.mock import Mock

import pytest

from app.credibility import Corroboration, EvidencePair, parse_published_at, score_evidence, score_source
from app.schemas import Evidence, SampleVerdict


def test_domain_reputation_matches_hostname_boundaries():
    unknown = score_source("https://unknown.example/story")
    assert score_source("https://science.isro.gov.in/report") > unknown
    assert score_source("https://www.thehindu.com/news") > unknown
    assert score_source("https://reuters.com/world") > unknown
    assert score_source("https://isro.gov.in.unknown.example/claim") == unknown
    assert score_source("https://isro.gov.in@unknown.example/claim") == unknown


@pytest.mark.parametrize("agreement", [-10, 0, 0.5, 1, 10, float("nan"), float("inf")])
def test_scores_stay_bounded(agreement):
    assert 0 <= score_source("https://www.pib.gov.in/release", date.today(), agreement) <= 1


def test_recency_and_corroboration_are_small_positive_signals():
    url = "https://reuters.com/report"
    today = date.today()
    unknown_date = score_source(url)
    assert score_source(url, today + timedelta(days=1)) == unknown_date
    assert score_source(url, "undated") == unknown_date
    assert score_source(url, today - timedelta(days=3650)) < unknown_date < score_source(url, today)
    assert score_source(url, today, agreement=1) - score_source(url, today) == pytest.approx(0.10)
    assert parse_published_at("Mon, 07 Nov 2022 12:00:00 GMT") == date(2022, 11, 7)


def test_corroboration_counts_distinct_publishers_and_excludes_copies():
    items = [
        Evidence(id="E1", url="https://bbc.com/story", title="One", text="Original reporting."),
        Evidence(id="E2", url="https://news.bbc.co.uk/story", title="Two", text="Same publisher."),
        Evidence(id="E3", url="https://news.paper.co.in/story", title="Three", text="Separate reporting."),
        Evidence(id="E4", url="https://blog.paper.co.in/story", title="Four", text="Another report."),
        Evidence(id="E5", url="https://elsewhere.example/story", title="Five", text=" Separate  reporting. "),
    ]
    pairs = [EvidencePair(first_id=a, second_id=b) for a, b in (
        ("E1", "E1"), ("E1", "E2"), ("E1", "E3"), ("E1", "E5"), ("E3", "E4"),
        ("E3", "E5"), ("E1", "invented"),
    )]
    score_evidence(items, pairs)
    assert items[0].credibility_score == score_source(items[0].url, agreement=0.5)
    assert items[1].credibility_score == score_source(items[1].url)
    assert items[2].credibility_score == score_source(items[2].url, agreement=0.5)
    assert items[3].credibility_score == score_source(items[3].url)


def test_reader_extracts_date_and_keeps_the_text_api(monkeypatch):
    from app.tools import reader

    url = "https://example.com/event"
    article = ("The observatory measured the signal over several months. Its published report "
               "explained how all the readings were independently reviewed and examined for errors. "
               "The team shared its measurements with readers and explained the remaining uncertainty.")
    html = (f'<html><head><title>Observatory report</title>'
            f'<meta property="article:published_time" content="2024-01-02T10:00:00Z">'
            f'</head><body><article><p>{article}</p></article></body></html>').encode()
    monkeypatch.setattr(reader, "_download", lambda _url: (html, "text/html", url))
    page = reader.fetch_page("https://example.net/link")
    assert page.url == url
    assert page.published_at == date(2024, 1, 2)
    assert reader.fetch_text(url) == page.text


@pytest.mark.parametrize("text", [
    "Landing report\nThe spacecraft landed on January 20, 2024.",
    "Landing report\nJanuary 20, 2024\nJanuary 29, 2024\nMission update",
])
def test_reader_ignores_body_dates_and_ambiguous_headers(text):
    from app.tools.reader import _visible_publication_date

    assert _visible_publication_date(text) is None


@pytest.mark.parametrize("corroboration_fails", [False, True])
def test_agent_scores_evidence_before_verdict(monkeypatch, corroboration_fails):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    from app import agent

    gathered = agent.Agent()
    gathered._add("https://isro.gov.in/update", "Update", "The mission launched at noon.", date(2024, 1, 2))
    gathered._add("https://reuters.com/report", "Report", "The launch took place at 12 p.m.")
    monkeypatch.setattr(agent, "gather_evidence", lambda _claim, **_options: gathered)
    corroboration = Mock(
        return_value=Corroboration(pairs=[EvidencePair(first_id="E1", second_id="E2")]),
        side_effect=RuntimeError("Invalid response") if corroboration_fails else None,
    )
    monkeypatch.setattr(agent, "ask_structured", corroboration)
    judge = Mock(return_value=SampleVerdict(verdict="UNVERIFIABLE", reasoning="Sample", citations=[]))
    monkeypatch.setattr(agent, "ask_llm", judge)

    agent.agent_verify("The mission launched at noon.")

    assert "Source credibility" not in corroboration.call_args.args[0]
    prompt = judge.call_args.args[0]
    assert "Published: 2024-01-02" in prompt
    assert prompt.count("Source credibility:") == 2
    assert gathered.evidence[0].credibility_score == score_source(
        gathered.evidence[0].url, date(2024, 1, 2), agreement=0 if corroboration_fails else 0.5,
    )


def test_old_evidence_without_scoring_fields_keeps_its_original_format(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    from app.verify import format_evidence

    saved = Evidence.model_validate({"id": "E1", "url": "https://a.example", "title": "A", "text": "Text"})
    assert format_evidence([saved]) == "[E1] A\nhttps://a.example\nText"
