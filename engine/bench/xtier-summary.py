#!/usr/bin/env python3
"""engine/bench/xtier-summary.py: the expert-tiers ABAB table (research/EXPERT-TIERS.md) from xtier-results/ARM-PASS.

Per arm and pass: median decode t/s at 1K / 4K / 14K, median prefill t/s, the tier lines of the server log; per arm
the mean of its passes and the change against arm a (plain --fit layer split). Same-output check at temperature 0:
every (size, run) answer compared with arm o (same --cpu-moe layout, flag off) and with arm a.
Writes xtier-results/SUMMARY.md and prints it."""
import json, os, re, statistics, sys

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xtier-results")
NAMES = {"a": "A plain --fit layer split", "o": "O --cpu-moe, flag off (reference)", "b": "B hotx static pin, GPU1",
         "c": "C tiers, main = GPU0", "d": "D tiers, main = GPU1", "e": "E tiers, main = auto", "f": "F tiers, layout layer (own GPU only)"}
SIZES = [1024, 4096, 14336]


def load(d):
    p = os.path.join(RES, d, "results.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


runs = {}
for d in sorted(os.listdir(RES)) if os.path.isdir(RES) else []:
    m = re.fullmatch(r"([a-z])-(\d+)", d)
    if m:
        r = load(d)
        if r:
            runs[(m.group(1), int(m.group(2)))] = r


def med(rows, key, target):
    v = [x[key] for x in rows if x.get("target") == target and x.get("status") == "ok" and x.get(key)]
    return statistics.median(v) if v else None


def texts(r):
    return {(x["target"], x["run"]): x.get("text_full") or x.get("answer") or "" for x in r["rows"]}


def tier_lines(arm, p):
    log = os.path.join(RES, f"{arm}-{p}", "server.log")
    if not os.path.exists(log):
        return []
    out = []
    for line in open(log, errors="replace"):
        if "llama_expert_tiers:" in line or "llama_hot_experts:" in line or "GUARD" in line:
            out.append(line.strip()[-260:])
    keep = [l for l in out if "report" not in l]
    reps = [l for l in out if "report" in l]
    return keep[:8] + reps[-1:]


lines = ["# Expert tiers ABAB: Qwen3.6-35B-A3B Q8_0, 2x B50 + RAM", "",
         "decode t/s = median of 3 runs (ladder stream-timing, temperature 0); prefill t/s = median over all sizes.", "",
         "| arm | pass | decode 1K | decode 4K | decode 14K | prefill |", "|---|---|---|---|---|---|"]
agg = {}
for (arm, p), r in sorted(runs.items()):
    dec = [med(r["rows"], "decode_tps", s) for s in SIZES]
    pre = [med(r["rows"], "prefill_tps", s) for s in SIZES]
    pre_m = statistics.median([x for x in pre if x]) if any(pre) else None
    agg.setdefault(arm, []).append(dec + [pre_m])
    f = lambda v: "-" if v is None else f"{v:.2f}"
    lines.append(f"| {NAMES.get(arm, arm)} | {p} | " + " | ".join(f(v) for v in dec) + f" | {f(pre_m)} |")
lines += ["", "Mean of passes, change vs A:", "", "| arm | decode 1K | decode 4K | decode 14K | prefill |", "|---|---|---|---|---|"]
mean = {}
for arm, rows in agg.items():
    mean[arm] = [statistics.mean([r[i] for r in rows if r[i] is not None]) if any(r[i] is not None for r in rows) else None for i in range(4)]
for arm, m in sorted(mean.items()):
    cells = []
    for i, v in enumerate(m):
        base = mean.get("a", [None] * 4)[i]
        if v is None:
            cells.append("-")
        elif base and arm != "a":
            cells.append(f"{v:.2f} ({100 * (v / base - 1):+.1f}%)")
        else:
            cells.append(f"{v:.2f}")
    lines.append(f"| {NAMES.get(arm, arm)} | " + " | ".join(cells) + " |")
lines += ["", "Same output at temperature 0 (answers identical / compared; first differing character when not):", ""]
for ref in ("o", "a"):
    rr = runs.get((ref, 1))
    if not rr:
        continue
    rt = texts(rr)
    for (arm, p), r in sorted(runs.items()):
        if (arm, p) == (ref, 1):
            continue
        same, n, firsts = 0, 0, []
        for k, t in texts(r).items():
            if k in rt:
                n += 1
                if t == rt[k]:
                    same += 1
                else:
                    i = next((j for j, (x, y) in enumerate(zip(t, rt[k])) if x != y), min(len(t), len(rt[k])))
                    firsts.append(i)
        lines.append(f"- {arm}-{p} vs {ref}-1: {same}/{n} identical" + (f"; first difference at chars {sorted(firsts)}" if firsts else ""))
lines += ["", "Tier / pin lines from the server logs:", ""]
for (arm, p) in sorted(runs):
    tl = tier_lines(arm, p)
    if tl:
        lines.append(f"- {arm}-{p}:")
        lines += [f"    {l}" for l in tl]
open(os.path.join(RES, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
