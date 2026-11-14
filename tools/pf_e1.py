#!/usr/bin/env python3
"""b50-prefetch E1 report: is Flash-Next's run-to-run noise the mat-mul oneDNN path? (research/FLASHNEXT-NONDETERMINISM.md)

  python3 tools/pf_e1.py [DIR]      # DIR = demo_quality --out of the e1 arms (default state/pf/e1)

Pairs, each per prompt: the first step whose token or top-10 logprobs differ (None = bit-identical), plus
ae.quality.compare_g2. DNN on: fn-flags vs fn-flags2 (stored A/A, state/demoq), fn-flags vs fn-rep (across launches),
fn-rep vs its own repeat (same server). DNN off: fn-dnn0 vs fn-dnn0-2 (across launches), fn-dnn0 vs its repeat.
Confirmed = every DNN-off pair bit-identical while a DNN-on pair is not. stdlib only.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ae.quality import compare_g2  # noqa: E402


def first_diff(a: list[dict], b: list[dict]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x["tok"] != y["tok"] or x["top"] != y["top"]:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def pair(a: list[list[dict]], b: list[list[dict]]) -> dict:
    diffs = [first_diff(x, y) for x, y in zip(a, b)]
    return {"first_diff": diffs, "identical": sum(d is None for d in diffs), "prompts": len(diffs), **compare_g2(a, b)}


def load(d: str, name: str) -> dict | None:
    for base in (d, os.path.join(ROOT, "state", "demoq")):
        p = os.path.join(base, f"{name}.json")
        if os.path.exists(p):
            with open(p) as f:
                return json.load(f)
    return None


def report(d: str) -> dict:
    arms = {n: load(d, n) for n in ("fn-flags", "fn-flags2", "fn-rep", "fn-dnn0", "fn-dnn0-2")}
    g2 = {n: a.get("g2_steps") for n, a in arms.items() if a and a.get("g2_steps")}
    rep = {n: a.get("repeat_steps") for n, a in arms.items() if a and a.get("repeat_steps")}
    out: dict = {"pairs": {}}
    for label, x, y in (("on: fn-flags vs fn-flags2 (launches)", g2.get("fn-flags"), g2.get("fn-flags2")),
                        ("on: fn-flags vs fn-rep (launches)", g2.get("fn-flags"), g2.get("fn-rep")),
                        ("on: fn-rep vs repeat (same server)", g2.get("fn-rep"), rep.get("fn-rep")),
                        ("off: fn-dnn0 vs fn-dnn0-2 (launches)", g2.get("fn-dnn0"), g2.get("fn-dnn0-2")),
                        ("off: fn-dnn0 vs repeat (same server)", g2.get("fn-dnn0"), rep.get("fn-dnn0"))):
        if x and y:
            out["pairs"][label] = pair(x, y)
    tim = next((a["g2_timings"] for a in arms.values() if a and a.get("g2_timings") and a["g2_timings"][0].get("prompt_n")), None)
    out["prompt_n"] = [t.get("prompt_n") for t in tim] if tim else None
    out["prefill_tps"] = {n: [p.get("prompt_per_second") for p in a.get("prefill") or []] for n, a in arms.items() if a and a.get("prefill")}
    out["decode_tps_g2"] = {n: [t.get("predicted_per_second") for t in a.get("g2_timings") or []] for n, a in arms.items() if a}
    out["smoke"] = {n: (a.get("smoke") or {}).get("score") for n, a in arms.items() if a}
    out["errors"] = {n: a.get("error") for n, a in arms.items() if a and a.get("error")}
    on = [v for k, v in out["pairs"].items() if k.startswith("on:")]
    off = [v for k, v in out["pairs"].items() if k.startswith("off:")]
    if on and off:
        off_clean = all(v["identical"] == v["prompts"] for v in off)
        on_noisy = any(v["identical"] < v["prompts"] for v in on)
        out["verdict"] = ("oneDNN CONFIRMED" if off_clean and on_noisy else
                          "NOT oneDNN (still noisy with DNN=0)" if not off_clean else "inconclusive (DNN on was clean too)")
    return out


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    d = a[0] if a else os.path.join(ROOT, "state", "pf", "e1")
    r = report(d)
    with open(os.path.join(d, "e1-report.json"), "w") as f:
        json.dump(r, f, indent=1)
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
