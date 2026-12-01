"""Source credibility heuristics for evidence collected by the agent."""

from csv import DictReader
from dataclasses import dataclass
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from functools import cache
from math import isfinite
from pathlib import Path
from urllib.parse import urlsplit

from courlan import extract_domain
from pydantic import BaseModel

from app.schemas import Evidence


@dataclass(frozen=True)
class DomainRule:
    reputation: float
    publisher: str


class EvidencePair(BaseModel):
    first_id: str
    second_id: str


class Corroboration(BaseModel):
    pairs: list[EvidencePair]


@cache
def _domain_rules() -> dict[str, DomainRule]:
    with Path(__file__).with_name("source_reputation.csv").open(encoding="utf-8", newline="") as file:
        return {
            row["domain"]: DomainRule(float(row["reputation"]), row["publisher"])
            for row in DictReader(file)
        }


def _hostname(url: str) -> str:
    try:
        parsed = urlsplit(url)
        if parsed.scheme in {"http", "https"}:
            return (parsed.hostname or "").rstrip(".")
    except ValueError:
        pass
    return ""


def _domain_rule(host: str) -> DomainRule | None:
    rules = _domain_rules()
    labels = host.split(".")
    for index in range(len(labels)):
        rule = rules.get(".".join(labels[index:]))
        if rule is not None:
            return rule
    return None


def publisher_group(url: str) -> str:
    """Group subdomains and known alternate domains of the same publisher."""
    host = _hostname(url)
    rule = _domain_rule(host)
    if rule is not None and rule.publisher:
        return rule.publisher
    return (extract_domain(f"https://{host}") or host) if host else ""


def parse_published_at(value: object) -> date | None:
    """Read dates from page metadata, ISO timestamps, or RFC-style search results."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.strip()).date()
    except ValueError:
        try:
            return parsedate_to_datetime(value).date()
        except (ValueError, TypeError, OverflowError):
            return None


def _bounded(value: float) -> float:
    return max(0.0, min(1.0, value)) if isfinite(value) else 0.0


def score_source(url: str, published_at: date | datetime | str | None = None,
                 agreement: float = 0.0) -> float:
    """Combine domain reputation (85%), recency (5%), and corroboration (10%)."""
    rule = _domain_rule(_hostname(url))
    reputation = rule.reputation if rule is not None else 0.45
    published = parse_published_at(published_at)
    age_days = (date.today() - published).days if published is not None else -1
    recency = max(0.0, 1.0 - age_days / (5 * 365)) if age_days >= 0 else 0.5
    return _bounded(0.85 * reputation + 0.05 * recency + 0.10 * _bounded(agreement))


def score_evidence(evidence: list[Evidence], pairs: list[EvidencePair]) -> None:
    """Set each item's score, counting up to two distinct corroborating publishers."""
    publishers = {item.id: publisher_group(item.url) for item in evidence}
    excerpts = {item.id: " ".join(item.text.casefold().split()) for item in evidence}
    corroborators: dict[str, set[str]] = {item.id: set() for item in evidence}
    for pair in pairs:
        first, second = pair.first_id, pair.second_id
        if not publishers.get(first) or not publishers.get(second):
            continue
        if publishers[first] == publishers[second] or excerpts[first] == excerpts[second]:
            continue
        if excerpts[first] and excerpts[second]:
            corroborators[first].add(second)
            corroborators[second].add(first)

    for item in evidence:
        other_ids = corroborators[item.id]
        # Reprints of the same excerpt count once, even across several domains.
        count = min(len({publishers[id_] for id_ in other_ids}),
                    len({excerpts[id_] for id_ in other_ids}))
        item.credibility_score = score_source(item.url, item.published_at, min(count / 2, 1.0))
