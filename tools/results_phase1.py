#!/usr/bin/env python3
"""Write RESULTS-PHASE1.md: the current best result per Phase 1 model on ae-speed v1, generated from the stored
iteration results (state/iterations/*/<model_key>.json + plan.json + decision.json, abab.json). No hand edits.

  python3 tools/results_phase1.py [--state DIR] [--rules FILE] [--out FILE] [--check]

One row per (model, draft head on/off): the best clean @4K decode among stored ae-speed v1 results whose quality
check passed (no error, no swap, not cache-unstable). `--check` exits 1 if FILE differs from what would be written.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

AE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AE)

from ae.store import model_key  # noqa: E402

YARDSTICK = "ae-speed-v1"


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def head_state(cfg: dict) -> str:
    return "on" if cfg.get("spec") else "off"


def config_summary(cfg: dict) -> str:
    parts = [str(cfg.get("image")), f"split {cfg.get('split_mode')}"]
    if cfg.get("tensor_split"):
        parts.append("ts " + ",".join(str(x) for x in cfg["tensor_split"]))
    if cfg.get("n_cpu_moe"):
        parts.append(f"ncm {cfg['n_cpu_moe']}")
    sp = cfg.get("spec")
    if sp:
        parts.append(f"{sp.get('type')} n{sp.get('n_max')}")
    if cfg.get("tiered_by"):
        parts.append(str(cfg["tiered_by"]))
    extra = [a for a in (cfg.get("extra_args") or []) if str(a).startswith("--")]
    if extra:
        parts.append("flags " + " ".join(extra[:4]) + (" ..." if len(extra) > 4 else ""))
    return ", ".join(parts)


def _swapped(res: dict) -> bool:
    cs = res.get("container_swap") or {}
    return (cs.get("peak_mb", 0) > 200 or cs.get("out_mb", 0) > 50000 * 4096 / 2**20) if cs else \
        (res.get("swap_in_mb") or 0) > 256


def collect(state: str, mk: str, gguf: str) -> list[dict]:
    """Every clean ae-speed v1 result stored for this model, with its step's config, quality verdict and date."""
    out = []
    for rp in sorted(glob.glob(os.path.join(state, "iterations", "*", mk + ".json"))):
        step = os.path.basename(os.path.dirname(rp))
        res = _load(rp)
        if not isinstance(res, dict) or res.get("yardstick") != YARDSTICK or res.get("error") or res.get("draft"):
            continue
        if not all(isinstance(res.get(k), (int, float)) and res[k] > 0 for k in ("tg", "tg_4k", "pp")):
            continue
        if _swapped(res) or (res.get("c1") or {}).get("cache_unstable"):
            continue
        plan = _load(os.path.join(os.path.dirname(rp), "plan.json")) or {}
        cfg = next((x["config"] for x in plan.get("models", []) if x.get("gguf") == gguf), None)
        if cfg is None:
            continue
        dec = _load(os.path.join(os.path.dirname(rp), "decision.json")) or {}
        row = next((r for r in dec.get("rows", []) if r.get("model") == mk), {})
        q = row.get("quality")
        if not (q and q.get("pass")) and row.get("verdict") != "baseline":
            continue                                  # quality failed or never judged
        c1 = res.get("c1") or {}
        out.append({"step": step, "cfg": cfg, "res": res, "head": head_state(cfg),
                    "date": (dec.get("at") or "")[:10] or "-", "smoke": (res.get("smoke") or {}).get("score"),
                    "load": (res.get("loadavg_start") or [None])[0],
                    "c1": "yes" if c1 and not c1.get("cache_unstable") else "no record"})
    return out


def abab_confirmed(state: str, mk: str, step: str) -> str:
    """`yes (<abab step>)` if a stored ABAB verdict for this model confirmed `step` as the faster side."""
    for ap in sorted(glob.glob(os.path.join(state, "iterations", "abab-*", "abab.json"))):
        rep = _load(ap) or {}
        for r in rep.get("models", []):
            if r.get("model") != mk:
                continue
            if (r.get("verdict") == "better" and rep.get("b") == step) or (r.get("verdict") == "worse" and rep.get("a") == step):
                return f"yes ({rep.get('step')})"
    return "no"


def status(step: str, c1: str, abab: str, entry: dict | None) -> str:
    """UNCONFIRMED until the number is backed by an ABAB verdict or two confirming runs under C1; rules.json can also say
    so explicitly (measured_best[model]["unconfirmed"] = reason)."""
    if entry and entry.get("src") == step and entry.get("unconfirmed"):
        return "UNCONFIRMED: " + str(entry["unconfirmed"])
    if abab.startswith("yes"):
        return "confirmed (ABAB)"
    if entry and entry.get("src") == step and (entry.get("measured") or {}).get("confirming_runs", 0) >= 2:
        return "confirmed (two runs)"
    return "UNCONFIRMED: single run" + ("" if c1 == "yes" else ", no C1 cache record")


def _f(v, nd=1):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "-"


def build(state: str, set_json: dict, rules: dict | None = None) -> str:
    mbest = (rules or {}).get("measured_best", {}) or {}
    L = ["# Phase 1 results: current best per model on ae-speed v1", "",
         "Generated by `python3 tools/results_phase1.py` from `state/iterations/` (results, plans, decisions, ABAB reports). "
         "Do not hand-edit; rerun the tool. Yardstick: YARDSTICK.md (wall-clock decode, short = median of 3 x 256 tokens, "
         "@4K = median of 2 x 128 tokens after a ~3,650-token prompt, prefill = prompt tokens / time to first token).", "",
         "One row per model and draft-head state: the best @4K among stored clean runs (no error, no swap, not cache-unstable, "
         "quality check passed). `planner pick` marks the entry `rules.json` measured_best currently names. "
         "`C1 record` says the run carries a protocol C1 cache record (older runs do not). "
         "`ABAB-confirmed` is `yes` only if a stored `ae iter-abab` verdict made that step the faster side with both pairs agreeing. "
         "`status` is UNCONFIRMED for any number that is a single run, or has no protocol C1 cache record, until an ABAB verdict "
         "or two confirming runs back it (the Flash-Next 19.3 @4K of 045d is one warm-cache run and stays UNCONFIRMED until G0 "
         "re-baselines it under C1).", "",
         "| model | head | short t/s | @4K t/s | prefill t/s | smoke | config | step | date | load | C1 record | ABAB-confirmed | status | planner pick |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in set_json["models"]:
        mk = model_key(m["gguf"])
        label = mk.rsplit("-", 1)[0]
        runs = collect(state, mk, m["gguf"])
        pick = (mbest.get(mk) or {}).get("src")
        for head in ("on", "off"):
            cand = [r for r in runs if r["head"] == head]
            if not cand:
                L.append(f"| {label} | {head} | - | - | - | - | no stored clean run | - | - | - | - | - | - | - |")
                continue
            b = max(cand, key=lambda r: (r["res"]["tg_4k"], r["step"]))
            ab = abab_confirmed(state, mk, b["step"])
            L.append(f"| {label} | {head} | {_f(b['res']['tg'])} | {_f(b['res']['tg_4k'])} | {_f(b['res']['pp'])} | "
                     f"{b['smoke'] if b['smoke'] is not None else '-'} | {config_summary(b['cfg'])} | {b['step']} | {b['date']} | "
                     f"{_f(b['load'])} | {b['c1']} | {ab} | {status(b['step'], b['c1'], ab, mbest.get(mk))} | "
                     f"{'yes' if pick == b['step'] else 'no'} |")
    L.append("")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", default=os.path.join(AE, "state"))
    ap.add_argument("--rules", default=os.path.join(AE, "rules.json"))
    ap.add_argument("--out", default=os.path.join(AE, "RESULTS-PHASE1.md"))
    ap.add_argument("--check", action="store_true", help="exit 1 if --out is not what would be generated")
    a = ap.parse_args(argv)
    with open(os.path.join(AE, "bench", "set.json")) as f:
        st = json.load(f)
    rules = _load(a.rules)
    txt = build(a.state, st, rules)
    if a.check:
        cur = open(a.out).read() if os.path.exists(a.out) else None
        return 0 if cur == txt else 1
    with open(a.out, "w") as f:
        f.write(txt)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
