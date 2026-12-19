import json
import sys
from datetime import date
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.schemas import (ArticleClaim, ArticleClaims, ArticleReport, Citation, ClaimCandidate, ClaimScreen,
                         ExtractionResult, ReportHighlights, SampleVerdict, Vote)
from app.tools.reader import Page


@pytest.fixture
def check(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    from app import check

    return check


def test_article_cli_wires_extraction_voting_and_summary(check, monkeypatch, capsys):
    from app.voting import aggregate

    url = "https://example.org/article"
    canonical = f"{url}/"
    published = date(2024, 1, 20)
    texts = ["The launch succeeded.", "The rocket had two stages.", "The payload weighed a ton."]
    labels = ["SUPPORTED", "REFUTED", "UNVERIFIABLE"]
    article = " ".join(texts)
    claims = [ArticleClaim(claim_id=uuid4(), text=text, source_quote=text, span_start=article.index(text),
                           span_end=article.index(text) + len(text)) for text in texts]
    monkeypatch.setattr(check, "fetch_page", Mock(return_value=Page(canonical, article, published)))
    extract = Mock(return_value=ArticleClaims(claims=claims))
    monkeypatch.setattr(check, "extract_claims", extract)

    def verify(claim):
        label = labels[texts.index(claim.text)]
        citations = [] if label == "UNVERIFIABLE" else [
            Citation(evidence_id="E1", url="https://example.org/evidence", snippet="Evidence excerpt.")
        ]
        return aggregate(str(claim.claim_id), claim.text, [
            Vote(sample_index=0, verdict=label, reasoning="First majority rationale", citations=citations),
            Vote(sample_index=1, verdict=label, reasoning="Second majority rationale", citations=[]),
        ])

    monkeypatch.setattr(check, "verify_claim", Mock(side_effect=verify))
    refuted_id = str(claims[1].claim_id)
    select = Mock(return_value=ReportHighlights(claim_ids=[str(claims[0].claim_id), "invented", refuted_id, refuted_id]))
    monkeypatch.setattr(check, "ask_structured", select)
    monkeypatch.setattr(sys, "argv", ["app.check", url])

    check.main()

    report = ArticleReport.model_validate_json(capsys.readouterr().out)
    extract.assert_called_once_with(article, published_at=published)
    assert report.url == canonical
    assert report.counts.model_dump() == {"total": 3, "supported": 1, "refuted": 1, "unverifiable": 1}
    assert [claim.verdict for claim in report.claims] == labels
    assert all(claim.confidence == 1.0 for claim in report.claims)
    assert report.claims[1].citations == report.claims[1].votes[0].citations
    assert article[report.claims[1].span_start:report.claims[1].span_end] == texts[1]
    assert report.summary.count("The rocket had two stages") == 1
    assert "invented" not in report.summary
    assert "The launch succeeded" not in report.summary
    prompt = select.call_args.args[0]
    assert json.dumps(report.counts.model_dump(), separators=(",", ":")) in prompt


def test_empty_article_skips_voting_and_synthesis(check, monkeypatch):
    url = "https://example.org/article"
    monkeypatch.setattr(check, "fetch_page", Mock(return_value=Page(url, "Hello.", None)))
    monkeypatch.setattr(check, "extract_claims", Mock(return_value=ArticleClaims(claims=[])))
    vote = Mock()
    select = Mock()
    monkeypatch.setattr(check, "verify_claim", vote)
    monkeypatch.setattr(check, "ask_structured", select)

    report = check.check_article(url)

    assert report.counts.total == 0
    assert report.claims == []
    vote.assert_not_called()
    select.assert_not_called()


def test_split_keeps_vote_citations_when_summary_service_fails(check, monkeypatch):
    from app.voting import aggregate

    url = "https://example.org/article"
    article = "The payload weighed a ton."
    claim = ArticleClaim(claim_id=uuid4(), text=article, source_quote=article, span_start=0, span_end=len(article))
    citation = Citation(evidence_id="E1", url="https://example.org/evidence", snippet="Evidence excerpt.")
    result = aggregate(str(claim.claim_id), claim.text, [
        Vote(sample_index=0, verdict="SUPPORTED", citations=[citation]),
        Vote(sample_index=1, verdict="REFUTED", citations=[citation]),
        Vote(sample_index=2, verdict=None),
    ])
    monkeypatch.setattr(check, "fetch_page", Mock(return_value=Page(url, article, None)))
    monkeypatch.setattr(check, "extract_claims", Mock(return_value=ArticleClaims(claims=[claim])))
    monkeypatch.setattr(check, "verify_claim", Mock(return_value=result))
    monkeypatch.setattr(check, "ask_structured", Mock(side_effect=RuntimeError("Summary unavailable")))

    report = check.check_article(url)

    assert report.counts.unverifiable == 1
    assert report.claims[0].review_reason == "split"
    assert report.claims[0].citations == []
    assert report.claims[0].votes[0].citations == [citation]
    assert "The payload weighed a ton” was unverifiable" in report.summary


def test_article_verifies_current_status_against_the_visible_date(check, monkeypatch):
    from app import agent, extract
    from app.credibility import Corroboration
    from app.tools import reader

    release = "https://global.jaxa.jp/press/2024/01/20240120-1_e.html"
    published = date(2024, 1, 20)
    quote = "The solar cells are currently not generating power."
    html = f"""<html><body><article><h1>SLIM lunar landing results</h1>
        <p>January 20, 2024 (JST)</p><p>Japan Aerospace Exploration Agency</p>
        <p>The team confirmed its lunar lander reached the surface and sent a signal after landing.
        {quote} The mission team is prioritizing retrieval of the measurements collected during
        descent and plans to publish more information after reviewing the spacecraft data.</p>
        </article></body></html>""".encode()
    monkeypatch.setattr(reader, "_download", lambda _url: (html, "text/html", release))
    candidate = ClaimCandidate(kind="fact", text="SLIM's solar cells are currently not generating power.",
                               source_quote=quote)
    monkeypatch.setattr(extract, "ask_structured", Mock(side_effect=[
        ExtractionResult(claims=[candidate]), ClaimScreen(excluded=[]),
    ]))

    landing_briefing = "https://global.jaxa.jp/press/2024/01/file/jaxa_doc01_20240125_e.pdf#page=18"
    landing_evidence = "After SLIM landed on January 20, its solar cells were not producing power."

    def gather(claim_text, **_options):
        assert "as of 2024-01-20" in claim_text
        sources = agent.Agent()
        sources._add(landing_briefing, "Landing briefing", landing_evidence, date(2024, 1, 25))
        sources._add("https://example.com/later", "Later status", "The lander regained power on January 28.",
                     date(2024, 1, 29))
        return sources

    def judge(prompt, **_options):
        assert "as of 2024-01-20" in prompt
        assert "match the period" in prompt
        assert "Published: 2024-01-29" in prompt
        return SampleVerdict(verdict="SUPPORTED", reasoning="The briefing covers conditions at landing.",
                             citations=[Citation(evidence_id="E1", url=landing_briefing, snippet=landing_evidence)])

    monkeypatch.setattr(agent, "gather_evidence", gather)
    monkeypatch.setattr(agent, "ask_structured", Mock(return_value=Corroboration(pairs=[])))
    monkeypatch.setattr(agent, "ask_llm", judge)

    report = check.check_article(release)

    assert report.published_at == published
    claim, = report.claims
    assert claim.verdict == "SUPPORTED"
    assert claim.source_quote == quote == report.article_text[claim.span_start:claim.span_end]
    assert claim.citations[0].url == landing_briefing
