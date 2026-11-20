#!/usr/bin/env python3
"""prodcheck2: embedding, reranker and CPU-only MoE presets of production's models.ini, one image at a time.
  run mode (called by ladder/prodcheck.sh CAND prodcheck2): --base URL --out DIR --cand C --img I --args A
  compare mode: prodcheck2.py --compare DIR_A DIR_B --out DIR  (writes summary.md and compare.json)"""
import argparse, json, math, os, sys, time, urllib.request, urllib.error
ap = argparse.ArgumentParser()
ap.add_argument("--base"); ap.add_argument("--out", required=True); ap.add_argument("--cand"); ap.add_argument("--img"); ap.add_argument("--args", default="")
ap.add_argument("--compare", nargs=2)
a = ap.parse_args()
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
EMBED = ["nomic-embed-text-v1", "embeddinggemma-2-Q8_0"]
RERANK = ["qwen3-reranker-0.6b-q8_0"]
MOE = ["Qwen3.6-35B-A3B-UD-Q4_K_XL", "gemma-4-26B_q4_0-it"]
TEXTS = ["The cat sat on the mat.", "A kitten is resting on a rug.", "Quarterly revenue grew by twelve percent.",
         "How do I bake sourdough bread?", "Instructions for making a sourdough loaf."]
QUERY = "How do I bake sourdough bread at home?"
DOCS = ["Mix flour, water, salt and an active starter, let it rise overnight, then bake in a hot Dutch oven.",
        "The stock market closed higher on Tuesday after strong earnings.",
        "Sourdough needs a starter: a fermented mix of flour and water kept alive by regular feeding.",
        "Cats sleep for twelve to sixteen hours a day.",
        "Preheat the oven to 250 C and bake the loaf for 40 minutes, lid on for the first 20."]
CHAT = "Name the three primary colors of light and say in one sentence why screens use them."

def req(path, data, timeout=900):
    t0 = time.time()
    r = urllib.request.Request(a.base + path, json.dumps(data).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as f: code, body = f.status, f.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e: code, body = e.code, e.read().decode("utf-8", "replace")
    except Exception as e: return None, {"error": repr(e)[:500]}, round(time.time() - t0, 2)
    try: j = json.loads(body)
    except Exception: j = {"raw": body[:1500]}
    return code, j, round(time.time() - t0, 2)

def cos(u, v):
    return sum(x * y for x, y in zip(u, v)) / (math.sqrt(sum(x * x for x in u)) * math.sqrt(sum(y * y for y in v)))

def run():
    os.makedirs(a.out, exist_ok=True)
    R = {"cand": a.cand, "img": a.img, "args": a.args, "started": time.strftime("%FT%TZ", time.gmtime()), "embed": {}, "rerank": {}, "moe": {}}
    save = lambda: json.dump(R, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    log = lambda *x: print(time.strftime("%FT%TZ", time.gmtime()), "[prodcheck2 %s]" % a.cand, *x, flush=True)
    for m in EMBED:
        code, j, dt = req("/v1/embeddings", {"model": m, "input": TEXTS, "encoding_format": "float"})
        vecs = [d["embedding"] for d in sorted(j.get("data", []), key=lambda d: d["index"])] if code == 200 and isinstance(j, dict) else []
        R["embed"][m] = {"http": code, "wall_s_incl_load": dt, "dims": [len(v) for v in vecs], "vectors": vecs, "error": None if vecs else json.dumps(j)[:800]}
        log("embed", m, code, dt, R["embed"][m]["dims"][:1]); save()
    for m in RERANK:
        tries = []
        for path in ("/v1/rerank", "/rerank"):
            code, j, dt = req(path, {"model": m, "query": QUERY, "documents": DOCS, "top_n": len(DOCS)})
            res = j.get("results") if code == 200 and isinstance(j, dict) else None
            tries.append({"path": path, "http": code, "wall_s_incl_load": dt, "error": None if res else json.dumps(j)[:800]})
            if res:
                R["rerank"][m] = {"path": path, "http": code, "wall_s_incl_load": dt, "scores": {str(x["index"]): x.get("relevance_score", x.get("score")) for x in res}, "tries": tries}
                break
        else:
            R["rerank"][m] = {"scores": None, "tries": tries}
        log("rerank", m, json.dumps(R["rerank"][m])[:300]); save()
    for m in MOE:
        code, j, dt = req("/v1/chat/completions", {"model": m, "messages": [{"role": "user", "content": CHAT}], "temperature": 0, "top_k": 1, "seed": 42,
                                                    "max_tokens": 64, "cache_prompt": False}, timeout=1500)
        e = {"http": code, "wall_s_incl_load": dt}
        if code == 200 and isinstance(j, dict) and j.get("choices"):
            c = j["choices"][0]; t = j.get("timings") or {}
            e.update({"content": c["message"].get("content"), "reasoning": c["message"].get("reasoning_content"), "finish": c.get("finish_reason"),
                      "decode_tps": t.get("predicted_per_second"), "prefill_tps": t.get("prompt_per_second"), "decode_n": t.get("predicted_n")})
        else: e["error"] = json.dumps(j)[:800]
        R["moe"][m] = e; log("moe", m, json.dumps(e)[:300]); save()
    R["finished"] = time.strftime("%FT%TZ", time.gmtime()); save()

def compare():
    A, B = [json.load(open(os.path.join(d, "results.json"))) for d in a.compare]
    an, bn = A["cand"], B["cand"]; C = {"a": an, "b": bn, "embed": {}, "rerank": {}, "moe": {}}; ok = True; why = []
    L = ["# prodcheck2: embedding, reranker and CPU-only MoE presets, %s against %s" % (an, bn), "",
         "Images: %s `%s`; %s `%s`. Same args and models.ini copy as prodcheck (ladder/PRODCHECK.md). GPU1 only." % (an, A["img"], bn, B["img"]), "",
         "## Embedding", "", "| Preset | Dim %s / %s | Cosine per text (min) | related > unrelated (%s / %s) | Result |" % (an, bn, an, bn), "|---|---|---|---|---|"]
    for m in EMBED:
        ea, eb = A["embed"].get(m, {}), B["embed"].get(m, {}); va, vb = ea.get("vectors") or [], eb.get("vectors") or []
        if not va or not vb:
            both = (not va) and (not vb)  # not served on either image: a property of the preset, not a regression
            r = {"pass": both, "same_on_both": both, "error_a": ea.get("error"), "error_b": eb.get("error")}
            L.append("| %s | %s / %s | n/a | n/a | %s: %s |" % (m, ea.get("dims"), eb.get("dims"), "NOT SERVED ON EITHER IMAGE (same as baseline, not a regression)" if both else "FAIL",
                     (ea.get("error") or eb.get("error") or "")[:150]))
        else:
            cs = [round(cos(x, y), 5) for x, y in zip(va, vb)]
            rank = lambda v: cos(v[3], v[4]) > cos(v[0], v[2]) and cos(v[0], v[1]) > cos(v[0], v[2])
            p = len(va[0]) == len(vb[0]) and min(cs) >= 0.99 and rank(va) and rank(vb)
            r = {"pass": p, "dim_a": len(va[0]), "dim_b": len(vb[0]), "cos": cs, "min_cos": min(cs), "rank_a": rank(va), "rank_b": rank(vb),
                 "pairs_a": [round(cos(va[3], va[4]), 4), round(cos(va[0], va[1]), 4), round(cos(va[0], va[2]), 4)],
                 "pairs_b": [round(cos(vb[3], vb[4]), 4), round(cos(vb[0], vb[1]), 4), round(cos(vb[0], vb[2]), 4)]}
            L.append("| %s | %s / %s | %s (min %.4f) | %s / %s | %s |" % (m, r["dim_a"], r["dim_b"], ", ".join("%.4f" % c for c in cs), r["min_cos"], r["rank_a"], r["rank_b"], "PASS" if p else "FAIL"))
        C["embed"][m] = r; ok = ok and r["pass"]; r["pass"] or why.append("embedding " + m)
    L += ["", "Pairs checked: sourdough question vs sourdough instructions, and cat vs kitten, must both score above cat vs revenue. Pair cosines (bread, cat-kitten, cat-revenue) are in compare.json.", "",
          "## Reranker", "", "| Preset | Order %s | Order %s | Max score diff | Result |" % (an, bn), "|---|---|---|---|---|"]
    for m in RERANK:
        sa, sb = (A["rerank"].get(m) or {}).get("scores"), (B["rerank"].get(m) or {}).get("scores")
        if not sa or not sb:
            ea = "; ".join("%s %s %s" % (t["path"], t["http"], (t["error"] or "")[:120]) for t in (A["rerank"].get(m) or {}).get("tries", []))
            eb = "; ".join("%s %s %s" % (t["path"], t["http"], (t["error"] or "")[:120]) for t in (B["rerank"].get(m) or {}).get("tries", []))
            same_fail = (not sa) and (not sb)
            r = {"pass": same_fail, "same_on_both": same_fail, "scores_a": sa, "scores_b": sb, "err_a": ea, "err_b": eb}
            L.append("| %s | %s | %s | n/a | %s |" % (m, "no scores: " + ea if not sa else "ok", "no scores: " + eb if not sb else "ok",
                     "NO RERANK ON EITHER IMAGE (same as baseline, not a regression)" if same_fail else "FAIL"))
        else:
            oa = sorted(sa, key=lambda k: -sa[k]); ob = sorted(sb, key=lambda k: -sb[k]); md = max(abs(sa[k] - sb[k]) for k in sa)
            r = {"pass": oa == ob, "order_a": oa, "order_b": ob, "max_diff": md, "scores_a": sa, "scores_b": sb}
            L.append("| %s | %s | %s | %.4g | %s |" % (m, " > ".join(oa), " > ".join(ob), md, "PASS" if oa == ob else "FAIL"))
        C["rerank"][m] = r; ok = ok and r["pass"]; r["pass"] or why.append("reranker " + m)
    L += ["", "Documents 0 to 4: 0 and 4 are bread-baking steps, 2 is about starters, 1 and 3 are unrelated. Scores per document are in compare.json.", "",
          "## CPU-only MoE presets (temperature 0, 64 tokens)", "", "| Preset | Loads %s / %s (s incl. load) | Decode tok/s %s / %s | Text same | Result |" % (an, bn, an, bn), "|---|---|---|---|---|"]
    TXT = ["", "Texts (content|reasoning):"]
    for m in MOE:
        xa, xb = A["moe"].get(m, {}), B["moe"].get(m, {})
        ta = (xa.get("content") or "") + "|" + (xa.get("reasoning") or ""); tb = (xb.get("content") or "") + "|" + (xb.get("reasoning") or "")
        la, lb = xa.get("http") == 200 and len(ta) > 5, xb.get("http") == 200 and len(tb) > 5
        r = {"pass": la, "loads_a": la, "loads_b": lb, "same_text": ta == tb, "decode_a": xa.get("decode_tps"), "decode_b": xb.get("decode_tps"),
             "text_a": ta[:400], "text_b": tb[:400], "err_a": xa.get("error"), "err_b": xb.get("error")}
        f = lambda v: "%.2f" % v if isinstance(v, (int, float)) else "n/a"
        L.append("| %s | %s / %s (%s / %s) | %s / %s | %s | %s |" % (m, la, lb, xa.get("wall_s_incl_load"), xb.get("wall_s_incl_load"), f(r["decode_a"]), f(r["decode_b"]), r["same_text"], "PASS" if la else "FAIL: " + (xa.get("error") or "")[:150]))
        C["moe"][m] = r; ok = ok and la; la or why.append("MoE " + m)
        TXT += ["", "%s text, %s: %r" % (m, an, ta[:300]), "", "%s text, %s: %r" % (m, bn, tb[:300])]
    L += TXT
    C["pass"] = ok; C["why"] = why
    L += ["", "Overall: %s%s" % ("PASS" if ok else "FAIL", "" if ok else " (" + ", ".join(why) + ")")]
    os.makedirs(a.out, exist_ok=True)
    json.dump(C, open(os.path.join(a.out, "compare.json"), "w"), indent=1)
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))

compare() if a.compare else run()
