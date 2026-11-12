#!/usr/bin/env python3
# usage: report_tables.py SCORES.json > tables.md
# Builds the data tables for REPORT.md from meta.tsv, runs/<model>/{speed.json,image.txt} and the scores.py JSON
# (pass1 tag: P1 and D runs of both new and existing models). Missing tasks count as 0 in means and are flagged with *.
import json, os, sys, csv
NM = os.path.expanduser("~/noevia-work/newmodels")
S = json.load(open(sys.argv[1]))
P1 = ["mmlu_pro", "gpqa", "ifeval", "svg_art", "math", "math_tools", "humaneval", "humaneval_tools", "mbpp"]
D = ["bfcl", "minifix", "browse", "desk_a11y"]
ROLE = {"reasoning": ["mmlu_pro", "gpqa", "math"], "coding": ["humaneval", "humaneval_tools", "mbpp"],
        "tools": ["math_tools", "humaneval_tools"], "instr": ["ifeval"]}
meta = {r["model"]: r for r in csv.DictReader(open(f"{NM}/meta.tsv"), delimiter="\t")}
EXIST = {"ornith-122b": "Ornith-1.5-122B UD-Q3_K_XL tiered", "q38-27b-q6": "Qwen3.8-27B UD-Q6_K_XL", "q38-27b": "Qwen3.8-27B (Q4, P1 incomplete)",
         "q36-35b-a3b": "Qwen3.6-35B-A3B UD-Q4_K_XL", "q35-9b": "Qwen3.5-9B", "gemma4-12b": "Gemma4-12B",
         "heretic-9b": "Heretic-9B", "gemma4-26b-a4b": "Gemma4-26B-A4B QAT (superseded by -ud row, historical)"}
DROPPED = {"gemma4-26b-a4b"}  # owner 05:40Z re-added the UD quant as gemma4-26b-a4b-ud; only the old QAT row stays historical

def sc(m, t):
    v = S.get(m, {}).get(t)
    return None if not v or v[0] is None else v[0]

def mean(m, ts):
    vals = [sc(m, t) for t in ts]
    miss = sum(v is None for v in vals)
    return (sum(v or 0 for v in vals) / len(ts), miss) if ts else (None, 0)

def speed(m):
    try: d = json.load(open(f"{NM}/runs/{m}/speed.json"))
    except Exception: return {}
    try:  # swap check (owner 22:20Z): pswpin grew > 50k pages during the run -> speed invalid
        if open(f"{NM}/runs/{m}/swap.txt").read().split()[-1] == "SWAPPED":
            d = {k: (f"{v} SWAPPED" if k in ("tg4k_tps", "tg_short_tps", "pp4k_tps") else v) for k, v in d.items()}
    except Exception: pass
    return d

def img(m):
    try: return open(f"{NM}/runs/{m}/image.txt").read().strip().splitlines()[0]
    except Exception: return "-"

def f(v, miss=0): return "-" if v is None else f"{100*v:.1f}" + ("*" * (1 if miss else 0))

models = [m for m in meta if not m.startswith("lfm25-")]
tested = [m for m in models if m in S and any(sc(m, t) is not None for t in P1)]
allm = tested + [m for m in EXIST if m in S]

print("## Models under test\n")
print("| model | lab | released | licence | total / active | type | quant | GGUF GB | placement | image | load s | 4K decode t/s | 4K prefill t/s |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for m in models:
    r = meta[m]; s = speed(m)
    print(f"| {m} | {r['lab']} | {r['released']} | {r['licence']} | {r['total']} / {r['active']} | {r['type']} | {r['quant']} | {r['gguf GB']} | {r['placement']} | {img(m)} | {s.get('load_s','-')} | {s.get('tg4k_tps','-')} | {s.get('pp4k_tps','-')} |")

print("\n## Pass 1 (P1, thinking off): new models next to the existing ones\n")
print("Scores in %. P1 mean = mean of the 9 P1 tasks; a missing or errored task counts 0 and the mean gets a `*`.\n")
print("| model | " + " | ".join(P1) + " | **P1 mean** | reasoning | coding | tools | 4K tg t/s |")
print("|---|" + "---|" * (len(P1) + 5))
rows = []
for m in allm:
    pm, miss = mean(m, P1)
    rows.append((pm, m, miss))
for pm, m, miss in sorted(rows, reverse=True):
    name = m if m in tested else f"{m} (existing: {EXIST[m]})"
    if m in DROPPED: name = f"~~{m}~~ (dropped, historical)"
    tg = speed(m).get("tg4k_tps", "-")
    cells = [f(sc(m, t)) for t in P1]
    print(f"| {name} | " + " | ".join(cells) + f" | **{f(pm, miss)}** | {f(mean(m, ROLE['reasoning'])[0])} | {f(mean(m, ROLE['coding'])[0])} | {f(mean(m, ROLE['tools'])[0])} | {tg} |")

dm = [m for m in allm if any(sc(m, t) is not None for t in D)]
if dm:
    print("\n## Group D (agentic)\n")
    print("| model | " + " | ".join(D) + " | D mean |")
    print("|---|" + "---|" * (len(D) + 1))
    for m in dm:
        pm, miss = mean(m, D)
        print(f"| {m} | " + " | ".join(f(sc(m, t)) for t in D) + f" | {f(pm, miss)} |")

json.dump({m: {"p1": mean(m, P1)[0], "p1_missing": mean(m, P1)[1], **{k: mean(m, v)[0] for k, v in ROLE.items()},
               "tg4k": speed(m).get("tg4k_tps"), "pp4k": speed(m).get("pp4k_tps")} for m in allm},
          open(f"{NM}/runs/summary.json", "w"), indent=1)
