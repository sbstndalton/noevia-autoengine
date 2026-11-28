#!/usr/bin/env python3
"""KV hot/cold step (a) bench client: one long prompt (token ids, identical across arms), greedy, n_predict tokens.
usage: kvhot-bench.py PORT CORPUS NTOK NPRED OUT.json"""
import json, sys, time, urllib.request
port, corpus, ntok, npred, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
base = f"http://127.0.0.1:{port}"
def post(path, body, t=3600):
    r = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=t))
text = open(corpus, encoding="utf-8", errors="ignore").read()
toks = post("/tokenize", {"content": text[: ntok * 6]})["tokens"]
assert len(toks) >= ntok, f"corpus too short: {len(toks)} tokens"
toks = toks[:ntok]
# warm-up (short, not measured)
post("/completion", {"prompt": "Hello", "n_predict": 8, "temperature": 0, "cache_prompt": False})
t0 = time.time()
d = post("/completion", {"prompt": toks, "n_predict": npred, "temperature": 0, "top_k": 1, "cache_prompt": False,
                         "ignore_eos": True, "seed": 1})
wall = time.time() - t0
tm = d.get("timings", {})
res = {"prompt_tokens": tm.get("prompt_n"), "prefill_tps": tm.get("prompt_per_second"),
       "decode_tokens": tm.get("predicted_n"), "decode_tps": tm.get("predicted_per_second"), "wall_s": round(wall, 1),
       "content": d.get("content", "")}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "content"}))
