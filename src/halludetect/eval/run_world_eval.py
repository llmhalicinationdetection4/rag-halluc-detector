"""A small demonstration suite for the 'wrong context' loophole.

24 hand-written cases in four groups (6 well-known, Wikipedia-checkable facts each):
  A  context right, answer right                      expected: cleared
  B  context WRONG, answer right                      expected: context_conflict   (the loophole: a correct answer is flagged)
  C  context right, answer wrong                      expected: hallucination (or unverified)
  E  context WRONG, answer repeats the wrong context  expected: cleared_context_suspect

The thresholds of the outside-evidence check were fixed in advance and are not tuned on this suite. With only 24 cases it
illustrates the behaviour; it is not a benchmark. It needs internet access (Wikipedia) and the loaded models.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from halludetect.external import assess, cached_fetch, diagnose_claim, explain_error


def read_suite(path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_world_eval(detector=None, suite_path=None, fetch=None, out_dir=None, mode: str = "always") -> dict:
    from halludetect.config import REPO_ROOT, load_config

    cfg = load_config()
    out_dir = Path(out_dir or cfg.eval.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suite_path = Path(suite_path or REPO_ROOT / "data" / "sample" / "context_conflict_suite.jsonl")
    if detector is None:
        from halludetect.service import Detector

        detector = Detector(use_nli=True, use_hhem=True)

    if fetch is None:  # live Wikipedia, with an on-disk cache so a re-run reuses every lookup that already succeeded
        fetch = cached_fetch(out_dir / "cache" / "wikipedia")
    rows = []
    for case in read_suite(suite_path):
        out = assess(detector, case["context"], case["answer"], mode=mode, fetch=fetch)
        primary = out["models"][out["primary_engine"]]
        claims = out["world"]["claims"]
        category = out["verdict"]["category"]
        rows.append({"id": case["id"], "group": case["group"], "description": case["description"], "expected": "/".join(case["expected"]),
                     "predicted": category, "strict_ok": category == case["expected"][0], "lenient_ok": category in case["expected"],
                     "hhem_score": round(primary["score"], 3), "context_flagged": bool(primary["flagged"]),
                     "world_status": out["world"]["status"], "world_p_entail": round(claims[0]["p_entail"], 3) if claims else None,
                     "world_p_contra": round(claims[0]["p_contra"], 3) if claims else None,
                     "world_source": claims[0]["source"] if claims else None,
                     "world_error": (claims[0].get("error") if claims else None), "answer": case["answer"], "context": case["context"]})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "world_check_suite.csv", index=False)
    summary = (df.groupby("group").agg(cases=("id", "count"), strict_accuracy=("strict_ok", "mean"), lenient_accuracy=("lenient_ok", "mean"),
                                       context_flagged=("context_flagged", "mean")).round(3).reset_index())
    total = pd.DataFrame([{"group": "ALL", "cases": len(df), "strict_accuracy": round(df.strict_ok.mean(), 3),
                           "lenient_accuracy": round(df.lenient_ok.mean(), 3), "context_flagged": round(df.context_flagged.mean(), 3)}])
    summary = pd.concat([summary, total], ignore_index=True)
    summary.to_csv(out_dir / "world_check_summary.csv", index=False)
    print(summary.to_string(index=False))
    print("\nWhat each case produced:")
    print(df[["id", "description", "expected", "predicted", "hhem_score", "world_status"]].to_string(index=False))
    n_unavailable = int((df.world_status == "unavailable").sum())
    if n_unavailable:
        print(f"\n[warn] {n_unavailable} case(s) could not be checked because Wikipedia was unreachable (see the world_error column). "
              "Run `world-eval` again: lookups that worked are cached, so only the failed ones are repeated.")
    print(f"\nSaved world_check_suite.csv and world_check_summary.csv in {out_dir}")
    return {"cases": df, "summary": summary}


def _printable(text: str) -> str:
    """Text that the console can show (a Windows console may not know every character of a Wikipedia passage)."""
    import sys

    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    return text.encode(encoding, errors="replace").decode(encoding)


def run_world_diagnose(claim: str, detector=None, fetch=None, out_dir=None) -> dict:
    """Print and save every Wikipedia chunk found for one claim with its NLI scores. Read-only: no rule or threshold changes.

    Explains a surprising outside-evidence verdict: the chunk shown as evidence and the chunk that gave P(contradiction) can differ."""
    import textwrap

    from halludetect.config import load_config

    cfg = load_config()
    out_dir = Path(out_dir or cfg.eval.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if detector is None:
        from halludetect.service import Detector

        detector = Detector(use_nli=True, use_hhem=False)
    if getattr(detector, "nli", None) is None:
        raise RuntimeError("The NLI model is not loaded, so nothing can be diagnosed.")
    if fetch is None:
        fetch = cached_fetch(out_dir / "cache" / "wikipedia")
    out = diagnose_claim(claim, detector.nli, fetch=fetch)

    print(f"Claim: {_printable(claim)}")
    print(f"Result with the dashboard's rule: status={out['status']}, P(entail)={out['p_entail']:.3f}, P(contra)={out['p_contra']:.3f}")
    if out["error"]:
        print(f"[warn] Wikipedia lookup problem: {_printable(str(out['error']))} ({explain_error(out['error'])})")
    if not out["rows"]:
        print("No Wikipedia passage was found for this claim.")
        return out
    df = pd.DataFrame([{**{k: v for k, v in r.items() if k != "text"}, "text": r["text"]} for r in out["rows"]])
    df.insert(0, "claim", claim)
    for col in ("p_entail", "p_neutral", "p_contra"):
        df[col] = df[col].round(3)
    df.to_csv(out_dir / "world_diagnose.csv", index=False)
    print("\nEvery chunk found (E = shown as 'Best passage' = largest P(entailment); C = gave P(contradiction) = largest P(contradiction)):")
    table = df[["page", "chunk", "p_entail", "p_neutral", "p_contra"]].copy()
    table["mark"] = ["".join(m for m, flag in (("E", e), ("C", c)) if flag) for e, c in zip(df.shown_as_evidence, df.gave_p_contra)]
    print(_printable(table.to_string(index=False)))
    for _, row in df[df.shown_as_evidence | df.gave_p_contra].iterrows():
        marks = " and ".join(m for m, flag in (("shown as evidence (E)", row.shown_as_evidence), ("gave P(contradiction) (C)", row.gave_p_contra)) if flag)
        print(f"\n--- {row.page}, chunk {row.chunk}: {marks}")
        print(_printable(textwrap.fill(row.text, width=110)))
    print(f"\nSaved world_diagnose.csv in {out_dir} (it is overwritten by the next run).")
    return out
