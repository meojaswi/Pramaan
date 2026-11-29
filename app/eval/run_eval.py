"""LLM-only baseline vs the step-4 verifier on FEVER claims."""
import json
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from app.eval.baseline import llm_only
from app.eval.fever import LABELS, load_fever
from app.schemas import Evidence
from app.verify import ask_llm, build_evidence, check_citations, format_evidence

OUT = Path(__file__).resolve().parents[2] / "eval_results"
EVIDENCE = OUT / "evidence.jsonl"
PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


def read_rows(path) -> dict[str, dict]:
    """Rows of a JSONL file by claim id; empty if the file does not exist."""
    if not path.exists():
        return {}
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return {row["id"]: row for row in rows}


def append_row(path, row) -> None:
    OUT.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def get_evidence(c) -> list[Evidence]:
    """Search once per claim and save it, so every prompt sees the same evidence."""
    saved = read_rows(EVIDENCE).get(c["id"])
    if saved:
        return [Evidence.model_validate(e) for e in saved["evidence"]]
    evidence = build_evidence(c["claim"])
    append_row(EVIDENCE, {"id": c["id"], "claim": c["claim"],
                          "evidence": [e.model_dump(mode="json") for e in evidence]})
    return evidence


def run_baseline(c) -> dict:
    guess = llm_only(c["claim"])
    return {"pred": guess.verdict, "reasoning": guess.reasoning}


def verifier(prompt_file):
    template = (PROMPTS / prompt_file).read_text(encoding="utf-8")

    def run_one(c) -> dict:
        evidence = get_evidence(c)
        raw = ask_llm(template.format(claim_text=c["claim"],
                                      evidence_items=format_evidence(evidence)))
        final = check_citations(raw, evidence)
        return {"pred": final.verdict, "reasoning": final.reasoning,
                "citations": [x.model_dump(mode="json") for x in final.citations],
                "model_verdict": raw.verdict,    # before the citation check
                "model_citations": [x.model_dump(mode="json") for x in raw.citations]}

    return run_one


SYSTEMS = {
    "llm_only": run_baseline,
    "verifier_new_prompt": verifier("verify.md"),
}


def run(name, fn, claims) -> dict[str, dict]:
    """Run one system; rows already in its JSONL file are skipped."""
    path = OUT / f"{name}.jsonl"
    done = read_rows(path)
    for i, c in enumerate(claims, start=1):
        if c["id"] in done:
            continue
        try:
            result = fn(c)
        except Exception as err:               # not saved, so the next run retries it
            print(f"[{name}] FAILED {c['id']}: {type(err).__name__}: {err}", flush=True)
            continue
        row = {"id": c["id"], "claim": c["claim"], "gold": c["label"], **result}
        append_row(path, row)
        done[c["id"]] = row
        print(f"[{name}] {i}/{len(claims)} gold={c['label']:<12} pred={row['pred']}",
              flush=True)
    return done


def score(rows) -> tuple[float, float]:
    y_true = [r["gold"] for r in rows]
    y_pred = [r["pred"] for r in rows]
    return (accuracy_score(y_true, y_pred),
            f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0))


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    claims = load_fever(n)
    results = {name: run(name, fn, claims) for name, fn in SYSTEMS.items()}
    # score only the claims every system finished, so the numbers are comparable
    common = [c["id"] for c in claims if all(c["id"] in r for r in results.values())]
    if not common:
        sys.exit("No claim was finished by every system.")

    print(f"\n{'system':<20} {'n':>4} {'accuracy':>9} {'macro-F1':>9}")
    for name, rows in results.items():
        acc, f1 = score([rows[i] for i in common])
        print(f"{name:<20} {len(common):>4} {acc:>9.2f} {f1:>9.2f}")
