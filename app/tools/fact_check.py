"""Find published claim reviews through Google's Fact Check Tools API."""

import time

import httpx
from pydantic import BaseModel, HttpUrl, ValidationError

from app.calllog import log_call
from app.config import settings

SEARCH_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
MAX_REVIEWS = 5


class FactCheckMatch(BaseModel):
    url: HttpUrl
    claim: str
    title: str = ""
    publisher: str = ""
    rating: str = ""
    review_date: str = ""


def _parse_matches(claims: list) -> list[FactCheckMatch]:
    matches: dict[str, FactCheckMatch] = {}
    for claim in claims:
        if not isinstance(claim, dict) or not isinstance(claim.get("claimReview"), list):
            continue
        claim_text = claim.get("text")
        if not isinstance(claim_text, str) or not claim_text.strip():
            continue
        for review in claim["claimReview"]:
            if not isinstance(review, dict):
                continue
            publisher = review.get("publisher")
            if not isinstance(publisher, dict):
                publisher = {}
            try:
                match = FactCheckMatch(
                    url=review.get("url"),
                    claim=claim_text,
                    title=review.get("title") or "",
                    publisher=publisher.get("name") or publisher.get("site") or "",
                    rating=review.get("textualRating") or "",
                    review_date=review.get("reviewDate") or "",
                )
            except ValidationError:
                continue
            matches.setdefault(str(match.url), match)
            if len(matches) == MAX_REVIEWS:
                return list(matches.values())
    return list(matches.values())


def search_fact_checks(query: str) -> list[FactCheckMatch]:
    """Return up to five distinct review links, without fetching their pages."""
    query = query.strip()
    key = settings.google_fact_check_api_key
    if not query or not key:
        return []

    started = time.perf_counter()
    try:
        response = httpx.get(
            SEARCH_URL,
            params={"query": query, "languageCode": "en", "pageSize": MAX_REVIEWS},
            headers={"X-Goog-Api-Key": key},
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        claims = payload.get("claims", []) if isinstance(payload, dict) else None
        if not isinstance(claims, list):
            raise ValueError("Expected a claims list")
    except (httpx.HTTPError, ValueError) as error:
        log_call("search", "google_fact_check", started, type(error).__name__)
        if isinstance(error, httpx.HTTPStatusError):
            raise RuntimeError(f"Google Fact Check returned HTTP {error.response.status_code}.") from None
        raise RuntimeError("Google Fact Check lookup unavailable.") from None

    matches = _parse_matches(claims)
    log_call("search", "google_fact_check", started, "ok", results=len(matches))
    return matches
