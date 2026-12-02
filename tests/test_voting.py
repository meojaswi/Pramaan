import json
import sys
from dataclasses import replace
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.retry import RetriesExhausted
from app.schemas import ArticleClaim, Citation, SampleVerdict, Vote


@pytest.fixture
def voting(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    from app import voting

    monkeypatch.setattr(voting, "log_call", Mock())
    return voting


def sample_verdict(label, index):
    citations = [] if label == "UNVERIFIABLE" else [Citation(
        evidence_id="E1", url=f"https://example.org/source/{index}", snippet=f"Evidence from pass {index + 1}.",
    )]
    return SampleVerdict(verdict=label, reasoning=f"Reason from pass {index + 1}", citations=citations)


@pytest.mark.parametrize(("outcomes", "final", "confidence", "review_reason", "majority_index"), [
    (["SUPPORTED", "SUPPORTED"], "SUPPORTED", 1.0, None, 0),
    (["SUPPORTED", "REFUTED", "REFUTED"], "REFUTED", 0.67, None, 1),
    (["SUPPORTED", "REFUTED", "UNVERIFIABLE"], "UNVERIFIABLE", 0.33, "split", None),
    ([None, "SUPPORTED", "SUPPORTED"], "SUPPORTED", 0.67, None, 1),
    (["SUPPORTED", None, "REFUTED"], "UNVERIFIABLE", 0.33, "split", None),
    ([None, None, "SUPPORTED"], "UNVERIFIABLE", 0.0, "samples_failed", None),
    (["UNVERIFIABLE", "UNVERIFIABLE"], "UNVERIFIABLE", 1.0, "no_evidence", 0),
])
def test_verify_claim_votes(voting, monkeypatch, outcomes, final, confidence, review_reason, majority_index):
    def fake_verify(claim, *, sample_index, reserve_query):
        label = outcomes[sample_index]
        if label is None:
            raise RetriesExhausted("test failure")
        return sample_verdict(label, sample_index), None

    fake = Mock(side_effect=fake_verify)
    monkeypatch.setattr(voting, "agent_verify", fake)

    result = voting.verify_claim("The mission launched at noon.")

    assert fake.call_count == len(outcomes)
    assert result.verdict == final
    assert result.confidence == confidence
    assert result.k == len(outcomes)
    assert result.needs_review is (review_reason is not None)
    assert result.review_reason == review_reason
    assert voting.log_call.call_args.kwargs["third_pass"] is (len(outcomes) == 3)
    assert voting.log_call.call_args.kwargs["review_reason"] == review_reason
    assert [vote.sample_index for vote in result.votes] == list(range(len(outcomes)))
    assert [vote.verdict for vote in result.votes] == outcomes
    for index, vote in enumerate(result.votes):
        if vote.verdict is None:
            assert vote.reasoning is None
            assert vote.citations == []
        else:
            expected = sample_verdict(vote.verdict, index)
            assert vote.citations == expected.citations
            assert vote.reasoning == expected.reasoning
    if majority_index is not None:
        assert result.justification == f"Reason from pass {majority_index + 1}"
    elif review_reason == "split":
        assert "The checks disagreed" in result.justification
    else:
        assert "Only 1 of 3" in result.justification


def test_first_two_passes_run_in_parallel_and_skip_duplicate_search(voting, monkeypatch):
    from app import agent

    barrier = Barrier(2, timeout=5)
    search = Mock(return_value=[])
    monkeypatch.setattr(agent, "search", search)

    def fake_verify(claim, *, sample_index, reserve_query):
        barrier.wait()
        research = agent.Agent(reserve_query=reserve_query)
        query = (" SPACE mission   launch ", "space mission launch")[sample_index]
        research.web_search(query)
        return sample_verdict("SUPPORTED", sample_index), research

    monkeypatch.setattr(voting, "agent_verify", fake_verify)
    claim = ArticleClaim(claim_id=uuid4(), text="The mission launched at noon.",
                         source_quote="The mission launched at noon.")

    result = voting.verify_claim(claim)

    assert result.k == 2
    assert result.claim_id == str(claim.claim_id)
    search.assert_called_once()


def test_aggregate_uses_sample_order_for_the_justification(voting):
    votes = [
        Vote(sample_index=2, verdict="SUPPORTED", reasoning="Later majority vote"),
        Vote(sample_index=0, verdict="REFUTED", reasoning="Dissent"),
        Vote(sample_index=1, verdict="SUPPORTED", reasoning="First majority vote"),
    ]
    result = voting.aggregate("claim-1", "The mission launched at noon.", votes)
    assert result.justification == "First majority vote"
    assert [vote.sample_index for vote in result.votes] == [0, 1, 2]


def test_voting_uses_fresh_agent_conversations_and_first_pass_google_lookup(voting, monkeypatch):
    from app import agent

    completion = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        choices=[SimpleNamespace(message=SimpleNamespace(content="DONE", tool_calls=[]))],
    )
    groq = Mock(return_value=completion)
    monkeypatch.setattr(agent, "with_backoff", groq)
    monkeypatch.setattr(agent, "log_call", Mock())
    monkeypatch.setattr(agent, "settings", replace(agent.settings, google_fact_check_api_key="test-key"))
    lookup = Mock(return_value="No results.")
    monkeypatch.setattr(agent.Agent, "fact_check_lookup", lookup)
    judge = Mock(return_value=sample_verdict("UNVERIFIABLE", 0))
    monkeypatch.setattr(agent, "ask_llm", judge)

    claim = "The mission launched at noon."
    _, first = agent.agent_verify(claim, sample_index=0)
    _, second = agent.agent_verify(claim, sample_index=1)

    assert first is not second
    assert first.evidence is not second.evidence
    lookup.assert_called_once_with(query=claim)
    first_args, second_args = [call.kwargs for call in groq.call_args_list]
    assert first_args["messages"] is not second_args["messages"]
    assert first_args["messages"][1]["content"] != second_args["messages"][1]["content"]
    assert first_args["temperature"] == second_args["temperature"] == agent.SAMPLE_TEMPERATURE
    assert all(call.kwargs["temperature"] == agent.SAMPLE_TEMPERATURE for call in judge.call_args_list)


def test_cli_outputs_claim_result(voting, monkeypatch, capsys):
    def fake_verify(claim, *, sample_index, reserve_query):
        return sample_verdict("REFUTED", sample_index), None

    monkeypatch.setattr(voting, "agent_verify", fake_verify)
    monkeypatch.setattr(sys, "argv", ["app.voting", "The mission launched at noon."])

    voting.main()

    output = json.loads(capsys.readouterr().out)
    assert output["verdict"] == "REFUTED"
    assert output["confidence"] == 1.0
    assert output["k"] == len(output["votes"]) == 2
