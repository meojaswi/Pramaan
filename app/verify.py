
"""verify one claim with one LLM call, grounded in web evidence."""
import re, unicodedata
from rapidfuzz import fuzz
import logging
import re
import sys
from pathlib import Path

from groq import Groq
from pydantic import ValidationError

from app.config import settings
from app.schemas import Evidence, SampleVerdict
from app.tools.reader import fetch_text
from app.tools.search import search

log = logging.getLogger(__name__)

PROMPT = (Path(__file__).parent / "prompts" / "verify.md").read_text(encoding="utf-8")
MAX_EVIDENCE_CHARS = 1500
MIN_SNIPPET_CHARS = 300          # shorter snippets get the full page via the reader
client = Groq(api_key=settings.groq_api_key)

_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")
_QUOTES = {ord(c): "'" for c in "‘’‚‛′"} | {ord(c): '"' for c in "“”„‟″"}
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…)\s*")

def _part_in(part: str, text: str) -> bool:
    return part in text or fuzz.partial_ratio(part, text) >= 90

def find_snippet(snippet: str, evidence: list[Evidence]) -> Evidence | None:
    """The evidence item that contains every part of this snippet, or None."""
    parts = [p for p in (_norm(x) for x in _ELLIPSIS.split(snippet)) if len(p) >= 15]
    if not parts or not evidence:
        return None
    for e in evidence:
        text = _norm(e.text)
        if all(_part_in(p, text) for p in parts):
            return e
    log.info("No item contains all parts of %r", snippet[:80])
    return None

def build_evidence(claim: str, max_results: int = 5) -> list[Evidence]:
    evidence = []
    for i, r in enumerate(search(claim, max_results=max_results), start=1):
        text = r.content
        if len(text) < MIN_SNIPPET_CHARS:
            text = fetch_text(r.url) or text
        evidence.append(Evidence(id=f"E{i}", url=r.url, title=r.title,
                                 text=text[:MAX_EVIDENCE_CHARS]))
    return evidence


def format_evidence(evidence: list[Evidence]) -> str:
    if not evidence:
        return "(no evidence found)"
    return "\n\n".join(f"[{e.id}] {e.title}\n{e.url}\n{e.text}" for e in evidence)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).translate(_DASHES).translate(_QUOTES)
    return re.sub(r"\s+", " ", s).strip().lower()


def find_snippet(snippet: str, evidence: list[Evidence]) -> Evidence | None:
    """The evidence item that really contains this snippet, or None."""
    s = _norm(snippet)
    if not s or not evidence:
        return None
    for e in evidence:                                  # exact, in any item
        if s in _norm(e.text):
            return e
    best = max(evidence, key=lambda e: fuzz.partial_ratio(s, _norm(e.text)))
    score = fuzz.partial_ratio(s, _norm(best.text))
    log.info("Fuzzy best %s score %.0f for snippet %r", best.id, score, snippet[:80])
    return best if score >= 90 else None


def check_citations(v: SampleVerdict, evidence: list[Evidence]) -> SampleVerdict:
    """Keep only citations whose snippet is really in the evidence; fix wrong ids."""
    valid = []
    for c in v.citations:
        item = find_snippet(c.snippet, evidence)
        if item is None:
            log.info("Invalid citation [%s]: %r", c.evidence_id, c.snippet)
            continue
        valid.append(c.model_copy(update={"evidence_id": item.id, "url": item.url}))
    if v.verdict != "UNVERIFIABLE" and not valid:
        return SampleVerdict(verdict="UNVERIFIABLE",
                             reasoning=f"Downgraded, no valid citation. Model said: {v.reasoning}",
                             citations=[])
    return v.model_copy(update={"citations": valid})

def ask_llm(prompt: str) -> SampleVerdict:
    for attempt in range(2):     # one retry if the output doesn't fit the schema
        resp = client.chat.completions.create(
            model=settings.verify_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,     # samples in step 10 will use 0.5 to 0.8
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "sample_verdict",
                                "schema": SampleVerdict.model_json_schema()},
            },
        )
        try:
            return SampleVerdict.model_validate_json(resp.choices[0].message.content)
        except ValidationError as err:
            log.warning("Output did not match schema (attempt %d): %s", attempt + 1, err)
    raise RuntimeError("LLM output did not match the schema twice")


def verify_claim_once(claim: str) -> tuple[SampleVerdict, list[Evidence]]:
    evidence = build_evidence(claim)
    prompt = PROMPT.format(claim_text=claim, evidence_items=format_evidence(evidence))
    return check_citations(ask_llm(prompt), evidence), evidence


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    claims = sys.argv[1:] or [
        "Chandrayaan-3 landed near the Moon's south pole on 23 August 2023.",          # true
        "The Statue of Unity in Gujarat is taller than the Statue of Liberty.",        # true
        "Mount Everest is located in Bhutan.",                                         # false
        "India won the 2011 Cricket World Cup by defeating Australia in the final.",   # false
        "The Rampur Khurd village panchayat held its election on 3 March 2021.",       # obscure
    ]
    for claim in claims:
        verdict, evidence = verify_claim_once(claim)
        print(f"\nCLAIM: {claim}\n  -> {verdict.verdict}: {verdict.reasoning}")
        for c in verdict.citations:
            print(f"     [{c.evidence_id}] {c.url}\n         \"{c.snippet}\"")