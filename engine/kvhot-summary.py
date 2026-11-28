#!/usr/bin/env python3
"""Summarise a kvhot-bench.sh run: OUTDIR/summary.md; append it to research/KV-HOTCOLD.md and one line to LADDER.md.
usage: kvhot-summary.py OUTDIR LABEL"""
import json, os, re, sys, datetime
out, label = sys.argv[1], sys.argv[2]
arms = ["stock", "gpu", "ram", "hc2", "hc4"]
desc = {"stock": "stock image, KV on GPU", "gpu": "kvhot image, KV on GPU (flag off)", "ram": "kvhot image, -nkvo (all KV in RAM)",
        "hc2": "kvhot, LLAMA_KV_HOST_LAYERS=2", "hc4": "kvhot, LLAMA_KV_HOST_LAYERS=4"}
def kvbuf(arm):
    p = os.path.join(out, f"server-{arm}.log")
    if not os.path.exists(p): return ""
    t = open(p, errors="ignore").read()
    return "; ".join(sorted(set(m.group(0).strip() for m in re.finditer(r"(SYCL\d+|CPU)\s+KV buffer size\s*=\s*[\d.]+ MiB", t))))
ref = None
rows = []
for a in arms:
    p = os.path.join(out, a + ".json")
    if not os.path.exists(p):
        rows.append(f"| {a} | {desc[a]} | failed or not run | | | | {kvbuf(a)} |"); continue
    d = json.load(open(p))
    if a == "gpu": ref = d["content"]
    rows.append((a, d))
gpu = json.load(open(os.path.join(out, "gpu.json")))["content"] if os.path.exists(os.path.join(out, "gpu.json")) else None
lines = [f"### Measured: {label} ({datetime.datetime.utcnow():%Y-%m-%d %H:%MZ}, GPU1, one run per arm)", "",
         "| arm | what | prompt tok | prefill tok/s | decode tok/s | output = gpu arm | KV buffers |", "|---|---|---|---|---|---|---|"]
for r in rows:
    if isinstance(r, str): lines.append(r); continue
    a, d = r
    same = "ref" if a == "gpu" else ("n/a" if gpu is None else ("yes" if d["content"] == gpu else "NO"))
    lines.append(f"| {a} | {desc[a]} | {d['prompt_tokens']} | {d['prefill_tps']:.1f} | {d['decode_tps']:.2f} | {same} | {kvbuf(a)} |")
lines.append("")
lines.append(f"Raw: `{out}` (arm JSON with the generated text, server logs).")
txt = "\n".join(lines) + "\n"
open(os.path.join(out, "summary.md"), "w").write(txt)
h = os.path.expanduser("~/noevia-work/autoengine/research/KV-HOTCOLD.md")
with open(h, "a") as f: f.write("\n" + txt)
def g(a, k):
    for r in rows:
        if not isinstance(r, str) and r[0] == a: return r[1][k]
    return None
def fmt(v, n=1): return "-" if v is None else f"{v:.{n}f}"
one = (f"- {datetime.datetime.utcnow():%Y-%m-%d %H:%MZ}: KV hot/cold step (a) ({label}, GPU1): decode tok/s GPU {fmt(g('gpu','decode_tps'))}, "
       f"-nkvo {fmt(g('ram','decode_tps'))}, 2 layers in RAM {fmt(g('hc2','decode_tps'))}, 4 in RAM {fmt(g('hc4','decode_tps'))}; "
       f"prefill {fmt(g('gpu','prefill_tps'),0)} / {fmt(g('ram','prefill_tps'),0)} / {fmt(g('hc2','prefill_tps'),0)} / {fmt(g('hc4','prefill_tps'),0)}. "
       f"Details: autoengine/research/KV-HOTCOLD.md.\n")
with open(os.path.expanduser("~/noevia-work/agents/newmodels2/ladder/LADDER.md"), "a") as f: f.write(one)
print(txt); print(one)
