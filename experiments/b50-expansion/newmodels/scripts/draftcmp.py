#!/usr/bin/env python3
# usage: draftcmp.py MODEL -> runs/MODEL/{sfx}/compare.json: draft vs no-draft 4K t/s, acceptance rate (server log),
# and whether the greedy (temperature 0) smoke/short outputs are identical (draft decoding must not change outputs).
import json, os, re, sys
NM = os.path.expanduser("~/noevia-work/newmodels"); m = sys.argv[1]; sfx = sys.argv[2] if len(sys.argv) > 2 else "draft"  # optional 2nd arg: runs/MODEL/<sfx>/ (draftsweep.sh)
b = json.load(open(f"{NM}/runs/{m}/speed.json")); d = json.load(open(f"{NM}/runs/{m}/{sfx}/speed.json"))
log = open(f"{NM}/runs/{m}/{sfx}/server.log", errors="replace").read()
acc = [float(x) for x in re.findall(r"draft acceptance(?: rate)?\s*=\s*([0-9.]+)", log)]
nacc = re.findall(r"\((\s*\d+) accepted\s*/\s*(\d+) generated\)", log)
tot = sum(int(a) for a, g in nacc), sum(int(g) for a, g in nacc)
def runs(x): return {r["name"]: r.get("content") for r in x.get("runs", []) if "content" in r}
rb, rd = runs(b), runs(d)
same = {k: rb[k] == rd.get(k) for k in rb}
out = {"model": m, "tg4k_base": b.get("tg4k_tps"), "tg4k_draft": d.get("tg4k_tps"), "pp4k_base": b.get("pp4k_tps"),
       "pp4k_draft": d.get("pp4k_tps"), "tg_short_base": b.get("tg_short_tps"), "tg_short_draft": d.get("tg_short_tps"),
       "acceptance_rate": (tot[0] / tot[1]) if tot[1] else (sum(acc) / len(acc) if acc else None),
       "accepted_generated": tot, "greedy_outputs_identical": same, "draft_status": d.get("status", "ok")}
json.dump(out, open(f"{NM}/runs/{m}/{sfx}/compare.json", "w"), indent=1); print(json.dumps(out))
