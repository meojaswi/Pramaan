"""Download FEVER paper_dev once and pick a balanced sample of claims."""
import json
import random
from pathlib import Path

import httpx

URL = "https://fever.ai/download/fever/paper_dev.jsonl"
DATA = Path(__file__).resolve().parents[2] / "data" / "fever_paper_dev.jsonl"
LABELS = ["SUPPORTED", "REFUTED", "UNVERIFIABLE"]
FEVER_MAP = {"SUPPORTS": "SUPPORTED", "REFUTES": "REFUTED", "NOT ENOUGH INFO": "UNVERIFIABLE"}


def _download() -> None:
    DATA.parent.mkdir(exist_ok=True)
    with httpx.stream("GET", URL, timeout=60, follow_redirects=True) as r:
        r.raise_for_status()
        with DATA.open("wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)


def load_fever(n: int = 50, seed: int = 42) -> list[dict]:
    """n claims, roughly equal per label; the same seed always gives the same claims."""
    if not DATA.exists():
        _download()
    by_label = {label: [] for label in LABELS}
    for line in DATA.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        label = FEVER_MAP[row["label"]]
        by_label[label].append({"id": str(row["id"]), "claim": row["claim"], "label": label})

    rng = random.Random(seed)
    claims = []
    for label in LABELS:
        claims += rng.sample(by_label[label], n // len(LABELS))
    taken = {c["id"] for c in claims}
    rest = [c for label in LABELS for c in by_label[label] if c["id"] not in taken]
    claims += rng.sample(rest, n - len(claims))
    rng.shuffle(claims)
    return claims