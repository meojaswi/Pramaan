import json
import sys
from datetime import date
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from groq import BadRequestError

from app.schemas import ClaimCandidate, ClaimScreen, ExtractionResult


@pytest.fixture
def extractor(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    from app import extract

    return extract


@pytest.mark.parametrize(("article", "quote", "expected"), [
    ("🚀 Intro. It landed on Mars. More text.", "It landed on Mars.", "It landed on Mars."),
    ("Intro. The mission returned\n  three samples. End.", "the mission returned three samples.",
     "The mission returned\n  three samples."),
    ("Heading. It measured 25 kilometres. End.", "It measured 25 kilometers.",
     "It measured 25 kilometres."),
    ("Start. The rover team has published the full report. End.", "The rover team published the full report.",
     "The rover team has published the full report."),
])
def test_quote_offsets_select_the_original_passage(extractor, article, quote, expected):
    start, end = extractor.find_quote_span(article, quote)
    assert (start, end) == (article.index(expected), article.index(expected) + len(expected))
    assert article[start:end] == expected


@pytest.mark.parametrize("quote", [
    "",
    "The observatory first opened to the public in 1998.",
    "The observatory did not first open to the public in 1999.",
    "Its first flight was to the Moon.",
])
def test_uncertain_highlights_are_left_empty(extractor, quote):
    article = "The observatory first opened to the public in 1999."
    assert extractor.find_quote_span(article, quote) is None


def test_extraction_attaches_distinct_ids_and_keeps_unmatched_claims(extractor, monkeypatch):
    article = "Maya Chen won the championship. She finished in 51 seconds."
    extraction = Mock(side_effect=[
        ExtractionResult(claims=[
            ClaimCandidate(kind="fact", text="Maya Chen finished in 51 seconds.", source_quote="She finished in 51 seconds."),
            ClaimCandidate(kind="fact", text="Maya Chen won the championship.", source_quote="The trophy was awarded yesterday."),
            ClaimCandidate(kind="opinion", text="Maya Chen is brilliant.", source_quote="Maya Chen is brilliant."),
            ClaimCandidate(kind="fact", text="Maya Chen will win next year.", source_quote="She will win next year."),
        ]),
        ClaimScreen(excluded=[3]),
    ])
    monkeypatch.setattr(extractor, "ask_structured", extraction)

    first, second = extractor.extract_claims(article).claims

    assert first.claim_id != second.claim_id
    assert first.claim_id.version == second.claim_id.version == 4
    assert first.text == "Maya Chen finished in 51 seconds."
    assert article[first.span_start:first.span_end] == first.source_quote
    assert second.span_start is second.span_end is None
    assert second.source_quote == "The trophy was awarded yesterday."
    args, kwargs = extraction.call_args_list[0]
    assert article in args[0]
    assert args[1:3] == (ExtractionResult, "claim_extraction")
    assert kwargs["model"] == extractor.settings.groq_model
    assert kwargs["strict"] is True
    assert "You extract factual claims" in kwargs["system_prompt"]
    screen_prompt = extraction.call_args_list[1].args[0]
    assert "3. Maya Chen will win next year." in screen_prompt
    assert "is brilliant" not in screen_prompt


def test_blank_input_skips_model_call(extractor, monkeypatch):
    extraction = Mock()
    monkeypatch.setattr(extractor, "ask_structured", extraction)
    assert extractor.extract_claims(" \n\t ").claims == []
    extraction.assert_not_called()


def test_section_offsets_use_the_full_article(extractor, monkeypatch):
    first = "Maya Chen entered the race on Monday.\n"
    second = "She won the race on Friday."
    article = first + second
    monkeypatch.setattr(extractor, "SECTION_CHARS", len(first))
    extraction = Mock(side_effect=[
        ExtractionResult(claims=[ClaimCandidate(kind="fact", text=first.strip(), source_quote=first.strip())]),
        ExtractionResult(claims=[ClaimCandidate(kind="fact", text="Maya Chen won the race on Friday.", source_quote=second)]),
        ClaimScreen(excluded=[]),
    ])
    monkeypatch.setattr(extractor, "ask_structured", extraction)

    _, claim = extractor.extract_claims(article).claims

    assert claim.span_start == len(first)
    assert article[claim.span_start:claim.span_end] == second
    second_prompt = extraction.call_args_list[1].args[0]
    assert "Earlier article context for resolving references only" in second_prompt
    assert first.strip() in second_prompt


def test_cli_outputs_offsets_for_pasted_article(extractor, monkeypatch, capsys):
    article = "Maya Chen won the race."
    monkeypatch.setattr(sys, "argv", ["app.extract", "-"])
    monkeypatch.setattr(sys, "stdin", StringIO(article))
    extraction = ExtractionResult(claims=[ClaimCandidate(kind="fact", text=article, source_quote=article)])
    monkeypatch.setattr(extractor, "ask_structured", Mock(side_effect=[extraction, ClaimScreen(excluded=[])]))

    extractor.main()

    result = json.loads(capsys.readouterr().out)["claims"][0]
    assert result["text"] == article
    assert result["span_start"] == 0
    assert result["span_end"] == len(article)


def test_cli_uses_the_article_publication_date(extractor, monkeypatch, capsys):
    from app.tools.reader import Page

    url = "https://example.com/news"
    article = "Maya Chen won the race today."
    monkeypatch.setattr(sys, "argv", ["app.extract", url])
    fetch = Mock(return_value=Page(url, article, date(2024, 7, 2)))
    extraction = Mock(return_value=ExtractionResult(claims=[]))
    monkeypatch.setattr(extractor, "fetch_page", fetch)
    monkeypatch.setattr(extractor, "ask_structured", extraction)

    extractor.main()

    fetch.assert_called_once_with(url)
    assert "Publication date: 2024-07-02" in extraction.call_args.args[0]
    assert json.loads(capsys.readouterr().out) == {"claims": []}


def test_groq_output_rejection_retries_with_local_validation(extractor, monkeypatch):
    from app import verify

    article = "Maya Chen won the race."
    error = BadRequestError("Provider rejected generated JSON", response=httpx.Response(
        400, request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
    ), body={"error": {"code": "json_validate_failed"}})
    valid = ExtractionResult(claims=[ClaimCandidate(kind="fact", text=article, source_quote=article)])
    success = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        choices=[SimpleNamespace(message=SimpleNamespace(content=f"```json\n{valid.model_dump_json()}\n```"))],
    )
    screened = SimpleNamespace(
        usage=success.usage,
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"excluded": []}'))],
    )
    create = Mock(side_effect=[error, success, screened])
    monkeypatch.setattr(verify.client.chat.completions, "create", create)
    monkeypatch.setattr(verify, "log_call", Mock())

    assert extractor.extract_claims(article).claims[0].text == article
    first, second = [call.kwargs["response_format"] for call in create.call_args_list[:2]]
    assert first["json_schema"]["strict"] is True
    assert second == {"type": "text"}
