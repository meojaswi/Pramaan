"""Append one JSON line per LLM or search call to logs/calls.jsonl."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

LOG_FILE = Path(__file__).parent.parent / "logs" / "calls.jsonl"


def log_call(kind: str, name: str, started: float, status: str,
             tokens_in: int = 0, tokens_out: int = 0, **extra) -> None:
    LOG_FILE.parent.mkdir(exist_ok=True)
    row = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kind": kind,                    # "llm" or "search"
        "name": name,                    # model or search backend
        "status": status,                # "ok" or the error class
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "latency_ms": round((time.perf_counter() - started) * 1000),
        **extra,
    }
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")