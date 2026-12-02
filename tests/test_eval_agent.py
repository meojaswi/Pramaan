import sys
from unittest.mock import Mock

import httpx
import pytest
from groq import RateLimitError

from app import retry
from app.schemas import Vote


def test_full_agent_eval_runs_50_and_resumes(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    from app.eval import run_eval
    from app.voting import aggregate

    claims = [{"id": str(i), "claim": f"Claim {i}", "label": run_eval.LABELS[i % 3]} for i in range(50)]
    labels = {claim["claim"]: claim["label"] for claim in claims}
    vote = Mock(side_effect=lambda text, **_: aggregate(text, text, [
        Vote(sample_index=0, verdict=labels[text], reasoning="Agreement"),
        Vote(sample_index=1, verdict=labels[text], reasoning="Agreement"),
    ]))
    monkeypatch.setattr(run_eval, "verify_claim", vote)
    monkeypatch.setattr(run_eval, "load_fever", Mock(return_value=claims))
    monkeypatch.setattr(run_eval, "OUT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_eval", "50", "--system", "full_agent"])

    run_eval.main()
    run_eval.main()

    results = run_eval.read_rows(tmp_path / "full_agent.jsonl")
    assert len(results) == vote.call_count == 50
    assert results["0"]["pred"] == "SUPPORTED"
    assert len(results["0"]["votes"]) == 2
    assert capsys.readouterr().out.count("   50      1.00      1.00") == 2


def test_daily_quota_pauses_eval_without_checkpointing_failed_claim(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    from app.eval import run_eval

    rows = [{"id": "1", "claim": "First claim", "label": "SUPPORTED"},
            {"id": "2", "claim": "Second claim", "label": "REFUTED"}]
    monkeypatch.setattr(run_eval, "OUT", tmp_path)
    monkeypatch.setattr(run_eval, "load_fever", Mock(return_value=rows))
    monkeypatch.setitem(run_eval.SYSTEMS, "full_agent", Mock(side_effect=[
        {"pred": "SUPPORTED"}, retry.DailyQuotaExceeded("Daily quota"),
    ]))
    monkeypatch.setattr(sys, "argv", ["run_eval", "2", "--system", "full_agent"])

    with pytest.raises(SystemExit) as exit_info:
        run_eval.main()

    assert exit_info.value.code == 2
    assert list(run_eval.read_rows(tmp_path / "full_agent.jsonl")) == ["1"]
    assert "Paused at Groq's daily quota" in capsys.readouterr().err


def test_daily_rate_limit_skips_minute_retry(monkeypatch):
    rate_limit = RateLimitError("Daily limit", response=httpx.Response(
        429, headers={"retry-after": "610"}, request=httpx.Request("POST", "https://api.groq.com"),
    ), body={"error": {"message": "Rate limit reached on tokens per day (TPD)"}})
    sleep = Mock()
    monkeypatch.setattr(retry.time, "sleep", sleep)

    with pytest.raises(retry.DailyQuotaExceeded):
        retry.with_backoff(Mock(side_effect=rate_limit))

    sleep.assert_not_called()
