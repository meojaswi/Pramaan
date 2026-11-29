import threading

import pytest

from app.retry import RetriesExhausted
from app.schemas import SampleVerdict
from app.vote import verify_claim

S, R, U = "SUPPORTED", "REFUTED", "UNVERIFIABLE"
FAIL = None


def fake_agent(*outcomes):
    """A fake agent_verify: pass i returns outcomes[i]; FAIL raises. Records the calls."""
    calls = []

    def agent_verify(claim_text, sample_index):
        calls.append(sample_index)
        verdict = outcomes[sample_index]
        if verdict is FAIL:
            raise RetriesExhausted("gave up")
        return SampleVerdict(verdict=verdict, reasoning=f"pass {sample_index}", citations=[])

    return agent_verify, calls


@pytest.mark.parametrize("outcomes, verdict, confidence, k, reason", [
    # 2 of 2 agree: stop early
    ((S, S),          S, 1.0,   2, None),
    ((U, U),          U, 1.0,   2, "no_evidence"),
    # 2 of 3 agree
    ((S, R, R),       R, 2 / 3, 3, None),
    ((U, S, U),       U, 2 / 3, 3, "no_evidence"),
    # three-way split
    ((S, R, U),       U, 1 / 3, 3, "split"),
    # one failed pass
    ((FAIL, S, S),    S, 2 / 3, 3, None),
    ((R, FAIL, R),    R, 2 / 3, 3, None),
    ((S, FAIL, R),    U, 1 / 3, 3, "split"),
    ((S, R, FAIL),    U, 1 / 3, 3, "split"),
    # two or more failed passes
    ((FAIL, FAIL, S), U, 0.0,   3, "samples_failed"),
    ((S, FAIL, FAIL), U, 0.0,   3, "samples_failed"),
    ((FAIL, FAIL, FAIL), U, 0.0, 3, "samples_failed"),
])
def test_vote(outcomes, verdict, confidence, k, reason):
    agent_verify, calls = fake_agent(*outcomes)

    result = verify_claim("c1", "a claim", agent_verify)

    assert (result.verdict, result.k, result.review_reason) == (verdict, k, reason)
    assert result.confidence == pytest.approx(confidence)
    assert result.needs_review == (reason is not None)
    assert sorted(calls) == list(range(k))
    assert [v.verdict for v in result.votes] == list(outcomes)    # failed passes kept


def test_justification_comes_from_first_majority_pass():
    agent_verify, _ = fake_agent(S, R, R)

    assert verify_claim("c1", "a claim", agent_verify).justification == "pass 1"


def test_split_justification_is_written_in_code():
    agent_verify, _ = fake_agent(S, R, U)

    result = verify_claim("c1", "a claim", agent_verify)

    assert result.justification == (
        "The checks disagreed (1 SUPPORTED, 1 REFUTED, 1 UNVERIFIABLE).")


def test_first_two_passes_run_in_parallel():
    barrier = threading.Barrier(2, timeout=5)    # breaks unless both are in flight

    def agent_verify(claim_text, sample_index):
        barrier.wait()
        return SampleVerdict(verdict=S, reasoning="ok", citations=[])

    assert verify_claim("c1", "a claim", agent_verify).verdict == S


def test_unexpected_errors_are_not_counted_as_failed_passes():
    def agent_verify(claim_text, sample_index):
        raise KeyError("a bug")

    with pytest.raises(KeyError):
        verify_claim("c1", "a claim", agent_verify)
