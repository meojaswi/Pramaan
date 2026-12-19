"""Extract factual claims and their character spans from article text."""

import argparse
import re
import sys
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from uuid import uuid4

from rapidfuzz.fuzz import partial_ratio_alignment, ratio

from app.config import settings
from app.schemas import ArticleClaim, ArticleClaims, ClaimScreen, ExtractionResult
from app.tools.reader import fetch_page
from app.verify import ask_structured

PROMPTS = Path(__file__).parent / "prompts"
SYSTEM = (PROMPTS / "extract.md").read_text(encoding="utf-8")
SCREEN = (PROMPTS / "screen_claims.md").read_text(encoding="utf-8")
EXTRACTION_COMPLETION_TOKENS = 4096
SECTION_CHARS = 1600
CONTEXT_CHARS = 500
FUZZY_THRESHOLD = 90
MIN_FUZZY_CHARS = 12
_NUMBERS_AND_NEGATIONS = re.compile(r"\d+(?:[.,]\d+)*|\b(?:no|not|never|without)\b|n['’]t\b")
_RELATIVE_PRESENT = re.compile(r"\b(?:currently|as of now|at present|right now)\b", re.IGNORECASE)
_YEAR = re.compile(r"\b[12]\d{3}\b")


def find_quote_span(article_text: str, source_quote: str) -> tuple[int, int] | None:
    """Return zero-based, end-exclusive offsets into the original article text."""
    quote = source_quote.strip()
    if not quote:
        return None
    start = article_text.find(quote)
    if start >= 0:
        return start, start + len(quote)

    pattern = r"\s+".join(re.escape(word) for word in quote.split())
    match = re.search(pattern, article_text, flags=re.IGNORECASE)
    if match:
        return match.span()
    if len(quote) < MIN_FUZZY_CHARS:
        return None

    alignment = partial_ratio_alignment(quote, article_text, score_cutoff=FUZZY_THRESHOLD)
    if alignment is None:
        return None
    start, end = alignment.dest_start, alignment.dest_end

    # A fuzzy alignment can end inside a word when the copied quote lost a character.
    while start > 0 and article_text[start - 1:start + 1].isalnum():
        start -= 1
    while end < len(article_text) and article_text[end - 1:end + 1].isalnum():
        end += 1
    if quote[-1] in ".!?" and article_text[end:end + 1] == quote[-1]:
        end += 1

    passage = article_text[start:end]
    start += len(passage) - len(passage.lstrip())
    end -= len(passage) - len(passage.rstrip())
    quote_normalized = " ".join(quote.casefold().split())
    passage_normalized = " ".join(passage.casefold().split())
    if _NUMBERS_AND_NEGATIONS.findall(quote_normalized) != _NUMBERS_AND_NEGATIONS.findall(passage_normalized):
        return None
    if ratio(quote_normalized, passage_normalized) < FUZZY_THRESHOLD:
        return None
    return start, end


def _sections(article_text: str) -> Iterator[tuple[int, str]]:
    start = 0
    while start < len(article_text):
        end = min(start + SECTION_CHARS, len(article_text))
        if end < len(article_text):
            middle = start + SECTION_CHARS // 2
            boundary = article_text.rfind("\n", middle, end)
            if boundary < 0:
                boundary = article_text.rfind(" ", middle, end)
            if boundary >= 0:
                end = boundary + 1
        yield start, article_text[start:end]
        start = end


def extract_claims(article_text: str, *, published_at: date | None = None) -> ArticleClaims:
    """Extract claims, then attach identifiers and highlights in Python."""
    if not article_text.strip():
        return ArticleClaims(claims=[])

    publication_date = published_at.isoformat() if published_at is not None else "unknown"
    model = settings.groq_model
    effort = "low" if model.startswith("openai/gpt-oss-") else None
    claims: dict[str, ArticleClaim] = {}
    for offset, section in _sections(article_text):
        if not section.strip():
            continue
        prompt = f"Publication date: {publication_date}\n\n"
        if offset:
            earlier = article_text[max(0, offset - CONTEXT_CHARS):offset]
            prompt += f"Earlier article context for resolving references only:\n{earlier}\n\n"
        prompt += f"Article section to extract from:\n{section}"
        extracted = ask_structured(
            prompt, ExtractionResult, "claim_extraction", temperature=0.2, model=model,
            system_prompt=SYSTEM, strict=True, max_completion_tokens=EXTRACTION_COMPLETION_TOKENS,
            reasoning_effort=effort,
        )
        for item in extracted.claims:
            if item.kind != "fact":
                continue
            text = item.text
            if published_at is not None and _RELATIVE_PRESENT.search(text) and not _YEAR.search(text):
                text = f"{text.removesuffix('.')} (as of {publication_date})."
            key = " ".join(text.casefold().split())
            if key in claims and claims[key].span_start is not None:
                continue
            span = find_quote_span(section, item.source_quote)
            start, end = (offset + span[0], offset + span[1]) if span is not None else (None, None)
            claims[key] = ArticleClaim(
                claim_id=uuid4(),
                text=text,
                source_quote=article_text[start:end] if span is not None else item.source_quote,
                span_start=start,
                span_end=end,
            )
    candidates = list(claims.values())
    if not candidates:
        return ArticleClaims(claims=[])
    numbered = "\n".join(f"{i}. {claim.text}" for i, claim in enumerate(candidates, start=1))
    screen = ask_structured(
        numbered, ClaimScreen, "claim_screen", temperature=0.2, model=model,
        system_prompt=SCREEN, strict=True, max_completion_tokens=2048, reasoning_effort=effort,
    )
    excluded = set(screen.excluded)
    return ArticleClaims(claims=[claim for i, claim in enumerate(candidates, start=1) if i not in excluded])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Article URL, or - to read article text from standard input")
    args = parser.parse_args()
    if args.source == "-":
        result = extract_claims(sys.stdin.read())
    else:
        page = fetch_page(args.source)
        if page is None:
            parser.exit(1, "Could not read the article text.\n")
        result = extract_claims(page.text, published_at=page.published_at)
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
