"""Append LLM, search, and voting events to logs/calls.jsonl."""
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

LOG_FILE = Path(__file__).parent.parent / "logs" / "calls.jsonl"
_LOG_LOCK = Lock()
_CALLS: ContextVar[list[dict] | None] = ContextVar("calls", default=None)


@contextmanager
def record_calls() -> Iterator[list[dict]]:
    """Collect the rows logged inside this block, so the caller can total the tokens of one claim."""
    rows: list[dict] = []
    token = _CALLS.set(rows)
    try:
        yield rows
    finally:
        _CALLS.reset(token)


def log_call(kind: str, name: str, started: float, status: str,
             tokens_in: int = 0, tokens_out: int = 0, **extra) -> None:
    LOG_FILE.parent.mkdir(exist_ok=True)
    row = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kind": kind,                    # "llm", "search", or "voting"
        "name": name,                    # model or search backend
        "status": status,                # "ok" or the error class
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "latency_ms": round((time.perf_counter() - started) * 1000),
        **extra,
    }
    if (recorded := _CALLS.get()) is not None:
        recorded.append(row)
    with _LOG_LOCK, LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
