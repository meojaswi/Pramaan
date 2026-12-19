"""Evaluate the baselines and full voting agent on FEVER claims."""
import argparse
import json
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from app.agent import agent_verify
from app.calllog import record_calls
from app.eval.baseline import llm_only
from app.eval.fever import LABELS, load_fever
from app.passages import embedder
from app.retry import DailyQuotaExceeded
from app.schemas import Evidence
from app.verify import ask_llm, build_evidence, check_citations, format_evidence
from app.voting import verify_claim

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
    path.parent.mkdir(exist_ok=True)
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


def run_agent(c) -> dict:
    result = verify_claim(c["claim"], abort_on_daily_quota=True)
    return {"pred": result.verdict, "reasoning": result.justification,
            **result.model_dump(mode="json", exclude={"claim_text", "justification"})}


def single_pass(passage_retrieval: bool):
    """One agent pass without voting, for the before/after comparison of passage retrieval."""
    def run_one(c) -> dict:
        if passage_retrieval:
            embedder()      # fail here rather than silently score the fallback as passage retrieval
        verdict, agent = agent_verify(c["claim"], passage_retrieval=passage_retrieval)
        return {"pred": verdict.verdict, "reasoning": verdict.reasoning,
                "citations": [x.model_dump(mode="json") for x in verdict.citations],
                "evidence": [e.model_dump(mode="json") for e in agent.evidence],
                "pages_read": sum(step.startswith("read_page(") for step in agent.trace)}

    return run_one


BASELINES = {
    "llm_only": run_baseline,
    "verifier_new_prompt": verifier("verify.md"),
}
SYSTEMS = {**BASELINES, "full_agent": run_agent,
           "agent_page_start": single_pass(passage_retrieval=False),
           "agent_passages": single_pass(passage_retrieval=True)}


def run(names, claims) -> dict[str, dict]:
    """Run the systems claim by claim, so a run stopped by the quota leaves comparable pairs.

    Rows already in a system's JSONL file are skipped."""
    done = {name: read_rows(OUT / f"{name}.jsonl") for name in names}
    for i, c in enumerate(claims, start=1):
        for name in names:
            if c["id"] in done[name]:
                continue
            try:
                with record_calls() as calls:
                    result = SYSTEMS[name](c)
            except DailyQuotaExceeded:
                print(f"[{name}] Paused at Groq's daily quota. Run the same command again to resume.",
                      file=sys.stderr, flush=True)
                return done
            except Exception as err:               # not saved, so the next run retries it
                print(f"[{name}] FAILED {c['id']}: {type(err).__name__}: {err}", flush=True)
                continue
            row = {"id": c["id"], "claim": c["claim"], "gold": c["label"], **result}
            tokens = sum(call["tokens_in"] + call["tokens_out"] for call in calls)
            if tokens:                             # llm_only does not log its calls
                row["tokens"] = tokens
            append_row(OUT / f"{name}.jsonl", row)
            done[name][c["id"]] = row
            print(f"[{name}] {i}/{len(claims)} gold={c['label']:<12} pred={row['pred']}",
                  flush=True)
    return done


def tokens_per_claim(rows) -> str:
    """Mean tokens, or "-" if any row was saved before tokens were recorded."""
    counts = [r.get("tokens") for r in rows]
    return "-" if None in counts else f"{sum(counts) / len(counts):.0f}"


def score(rows) -> tuple[float, float]:
    y_true = [r["gold"] for r in rows]
    y_pred = [r["pred"] for r in rows]
    return (accuracy_score(y_true, y_pred),
            f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, nargs="?", default=50, help="Number of claims to evaluate")
    parser.add_argument("--system", action="append", choices=SYSTEMS,
                        help="System to run. Repeat to compare selected systems. Defaults to both baselines.")
    args = parser.parse_args()
    if args.n < 1:
        parser.error("the number of claims must be positive")
    claims = load_fever(args.n)
    names = dict.fromkeys(args.system or BASELINES)
    results = run(names, claims)
    # score only the claims every system finished, so the numbers are comparable
    common = [c["id"] for c in claims if all(c["id"] in r for r in results.values())]
    if not common:
        if names.keys() - BASELINES.keys():
            print(f"Completed 0/{len(claims)} claims across the selected systems.", file=sys.stderr)
            sys.exit(2)
        sys.exit("No claim was finished by every system.")

    print(f"\n{'system':<20} {'n':>4} {'accuracy':>9} {'macro-F1':>9} {'tokens/claim':>13}")
    for name, rows in results.items():
        shared = [rows[i] for i in common]
        acc, f1 = score(shared)
        print(f"{name:<20} {len(common):>4} {acc:>9.2f} {f1:>9.2f} {tokens_per_claim(shared):>13}")
    if len(common) != len(claims):
        print(f"Completed {len(common)}/{len(claims)} claims across the selected systems.", file=sys.stderr)
        if names.keys() - BASELINES.keys():
            sys.exit(2)


if __name__ == "__main__":
    main()
