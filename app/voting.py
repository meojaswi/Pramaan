"""Verify one claim with two parallel passes and a third when needed."""

import argparse
import logging
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Lock
from uuid import uuid4

from app.agent import agent_verify
from app.calllog import log_call
from app.retry import DailyQuotaExceeded
from app.schemas import ArticleClaim, ClaimResult, Label, ReviewReason, Vote

log = logging.getLogger(__name__)


def aggregate(claim_id: str, claim_text: str, votes: Sequence[Vote]) -> ClaimResult:
    """Count completed votes in sample order and keep every attempted pass."""
    ordered = sorted(votes, key=lambda vote: vote.sample_index)
    k = len(ordered)
    if k not in (2, 3) or [vote.sample_index for vote in ordered] != list(range(k)):
        raise ValueError("Expected two or three consecutive votes starting at sample zero")

    counts = Counter(vote.verdict for vote in ordered if vote.verdict is not None)
    completed = counts.total()
    verdict: Label = "UNVERIFIABLE"
    review_reason: ReviewReason | None
    if completed < 2:
        confidence = 0.0
        review_reason = "samples_failed"
        justification = f"Only {completed} of {k} verification passes finished. At least two are required."
    else:
        label, count = counts.most_common(1)[0]
        if count >= 2:
            verdict = label
            confidence = count / k
            review_reason = "no_evidence" if verdict == "UNVERIFIABLE" else None
            first_majority = next(vote for vote in ordered if vote.verdict == verdict)
            justification = first_majority.reasoning or f"{count} of {k} passes returned {verdict}."
        else:
            confidence = 1 / k
            review_reason = "split"
            tally = ", ".join(f"{count} {label}" for label, count in counts.items())
            justification = f"The checks disagreed ({tally})."

    return ClaimResult(
        claim_id=claim_id, claim_text=claim_text, verdict=verdict, confidence=round(confidence, 2),
        justification=justification, votes=ordered, k=k, needs_review=review_reason is not None,
        review_reason=review_reason,
    )


def _run_vote(claim_text: str, sample_index: int, reserve_query: Callable[[str], bool],
              *, abort_on_daily_quota: bool) -> Vote:
    try:
        result, _agent = agent_verify(claim_text, sample_index=sample_index, reserve_query=reserve_query)
        return Vote(sample_index=sample_index, verdict=result.verdict,
                    reasoning=result.reasoning, citations=result.citations)
    except Exception as error:
        if abort_on_daily_quota and isinstance(error, DailyQuotaExceeded):
            raise
        log.warning("Verification pass %d failed (%s)", sample_index + 1, type(error).__name__)
        return Vote(sample_index=sample_index, verdict=None)


def verify_claim(claim: ArticleClaim | str, *, abort_on_daily_quota: bool = False) -> ClaimResult:
    """Research the same claim in fresh conversations and vote on the results."""
    if isinstance(claim, ArticleClaim):
        claim_id = str(claim.claim_id)
        claim_text = claim.text
    else:
        claim_id = str(uuid4())
        claim_text = claim.strip()
    if not claim_text:
        raise ValueError("A claim must contain text")

    started = time.perf_counter()
    issued_queries: set[str] = set()
    query_lock = Lock()

    def reserve_query(query: str) -> bool:
        normalized = " ".join(query.casefold().split())
        with query_lock:
            if normalized in issued_queries:
                return False
            issued_queries.add(normalized)
            return True

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(copy_context().run, _run_vote, claim_text, index, reserve_query,
                                   abort_on_daily_quota=abort_on_daily_quota) for index in (0, 1)]
        votes = [future.result() for future in futures]

    first, second = votes
    if first.verdict is None or first.verdict != second.verdict:
        votes.append(_run_vote(claim_text, 2, reserve_query, abort_on_daily_quota=abort_on_daily_quota))
    result = aggregate(claim_id, claim_text, votes)
    try:
        log_call("voting", "claim_voting", started, "ok", claim_id=claim_id, k=result.k,
                 third_pass=result.k == 3, verdict=result.verdict, review_reason=result.review_reason)
    except OSError:
        log.warning("Could not write the voting summary for claim %s", claim_id)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("claim", help="A single checkable claim")
    args = parser.parse_args()
    if not args.claim.strip():
        parser.error("the claim must contain text")
    print(verify_claim(args.claim).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
