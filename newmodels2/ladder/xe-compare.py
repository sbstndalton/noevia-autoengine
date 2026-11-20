#!/usr/bin/env python3
"""ladder/xe-compare.py DIR_A DIR_B [OUT.md]: compare the temperature-0 answers of two xe-run.sh results
(same prompts by sha256): identical or not, and how many leading words agree before the first difference."""
import json, os, sys
A, B = sys.argv[1], sys.argv[2]
def load(d):
    out = {}
    s = json.load(open(os.path.join(d, "sanity.json")))
    for r in s["sanity"]: out[r["prompt_sha256"]] = ("sanity: " + r["prompt"][:50], r)
    p = os.path.join(d, "results.json")
    if os.path.exists(p):
        for r in json.load(open(p))["rows"]: out[r["prompt_sha256"]] = (f"timing {r.get('prompt_tokens')} tokens, run {r['run']}", r)
    return out
a, b = load(A), load(B)
lines = [f"# Answer comparison at temperature 0\n\nA = `{os.path.basename(A.rstrip('/'))}`, B = `{os.path.basename(B.rstrip('/'))}`. Same prompts (sha256 match).\n",
         "| prompt | identical | leading words equal | words A | words B | A starts | B starts |", "|---|---|---|---|---|---|---|"]
same = n = 0; fracs = []
for k, (name, ra) in a.items():
    if k not in b: continue
    rb = b[k][1]; ta, tb = (ra.get("answer") or ""), (rb.get("answer") or "")
    wa, wb = ta.split(), tb.split(); i = 0
    while i < min(len(wa), len(wb)) and wa[i] == wb[i]: i += 1
    n += 1; same += ta == tb; fracs.append(i / max(1, min(len(wa), len(wb))))
    cut = lambda t: t[:60].replace("\n", " ").replace("|", "/")
    lines.append(f"| {name} | {'yes' if ta == tb else 'no'} | {i} | {len(wa)} | {len(wb)} | {cut(ta)} | {cut(tb)} |")
lines.append(f"\n{same} of {n} answers identical. Mean share of the shorter answer that agrees before the first difference: {sum(fracs)/max(1,len(fracs)):.0%}.")
txt = "\n".join(lines) + "\n"; print(txt)
if len(sys.argv) > 3: open(sys.argv[3], "w").write(txt)
