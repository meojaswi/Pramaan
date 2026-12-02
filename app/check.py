"""Check the claims in an article and print a JSON report."""

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from groq import APIError

from app.extract import extract_claims
from app.retry import DailyQuotaExceeded, RetriesExhausted
from app.schemas import ArticleClaim, ArticleReport, ReportClaim, ReportHighlights, VerdictCounts
from app.tools.reader import fetch_page
from app.verify import ask_structured
from app.voting import verify_claim

PROMPT = (Path(__file__).parent / "prompts" / "report.md").read_text(encoding="utf-8")
log = logging.getLogger(__name__)


def _check_claim(claim: ArticleClaim) -> ReportClaim:
    result = verify_claim(claim)
    citations = []
    if result.review_reason not in {"split", "samples_failed"}:
        first_majority = next(vote for vote in result.votes if vote.verdict == result.verdict)
        citations = first_majority.citations
    return ReportClaim(
        **result.model_dump(), source_quote=claim.source_quote, span_start=claim.span_start,
        span_end=claim.span_end, citations=citations,
    )


def summarize(article_text: str, claims: list[ReportClaim], counts: VerdictCounts) -> str:
    if not claims:
        return "The article yielded no checkable claims."

    noun = "claim" if counts.total == 1 else "claims"
    summary = (f"Checked {counts.total} {noun}. The results were {counts.supported} supported, "
               f"{counts.refuted} refuted, and {counts.unverifiable} unverifiable.")
    candidates = {claim.claim_id: claim for claim in claims if claim.verdict != "SUPPORTED"}
    if not candidates:
        return summary

    prompt = PROMPT.format(article_text=article_text, counts_json=counts.model_dump_json(),
                           verdicts_json=json.dumps([
                               {"id": claim.claim_id, "text": claim.claim_text, "verdict": claim.verdict}
                               for claim in claims
                           ], ensure_ascii=False))
    try:
        selection = ask_structured(prompt, ReportHighlights, "report_highlights", temperature=0.2, strict=True)
        selected_ids = [claim_id for claim_id in dict.fromkeys(selection.claim_ids) if claim_id in candidates]
    except (APIError, RetriesExhausted, RuntimeError) as error:
        log.warning("Report highlight selection unavailable (%s)", type(error).__name__)
        selected_ids = []

    for claim_id in (selected_ids or list(candidates))[:2]:
        claim = candidates[claim_id]
        text = " ".join(claim.claim_text.split()).rstrip(".?!")
        summary += f' The claim “{text}” was {claim.verdict.lower()}.'
    return summary


def check_article(url: str) -> ArticleReport:
    page = fetch_page(url)
    if page is None:
        raise ValueError("Could not read the article text from the URL.")

    extracted = extract_claims(page.text, published_at=page.published_at)
    claims = [_check_claim(claim) for claim in extracted.claims]
    tally = Counter(claim.verdict for claim in claims)
    counts = VerdictCounts(total=len(claims), supported=tally["SUPPORTED"],
                           refuted=tally["REFUTED"], unverifiable=tally["UNVERIFIABLE"])
    return ArticleReport(url=page.url, published_at=page.published_at, article_text=page.text,
                         counts=counts, summary=summarize(page.text, claims, counts), claims=claims)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="URL of the article to check")
    args = parser.parse_args()
    try:
        report = check_article(args.url)
    except (ValueError, DailyQuotaExceeded) as error:
        parser.exit(1, f"{error}\n")
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
