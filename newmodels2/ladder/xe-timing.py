#!/usr/bin/env python3
"""ladder/xe-timing.py: the campaign's streaming timing run (stream-timing.py) for an engine with no /tokenize.

Same prompts, question, max_tokens and fields as stream-timing.py. Differences:
  - prompt size comes from a fixed characters-per-token figure (--cpt, the Qwen tokenizer's 4.055 from the
    campaign), not from /tokenize; the real token count is the server's own usage record;
  - it runs INSIDE the server's container (docker exec), against 127.0.0.1, so no host port is opened;
  - --wait S polls /health first (XeMaya: until "loaded" is true; llama.cpp: until status ok);
  - --sanity sends fixed temperature-0 prompts first and keeps the whole answers (for an engine-to-engine comparison);
  - every row keeps the full answer and its sha256; thinking is switched off by chat_template_kwargs.
Exit 0 if every request gave a first token and a usage record, 1 otherwise, 7 if the server never became ready.
"""
import argparse, hashlib, json, os, statistics, sys, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--base", default="http://127.0.0.1:8095")
ap.add_argument("--corpus", required=True)
ap.add_argument("--sizes", default="1024,4096,14336"); ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--max-tokens", type=int, default=2048); ap.add_argument("--note", default="")
ap.add_argument("--cpt", type=float, default=4.5); ap.add_argument("--wait", type=int, default=0)
ap.add_argument("--sanity", action="store_true"); ap.add_argument("--sanity-max-tokens", type=int, default=300)
ap.add_argument("--no-timing", action="store_true")
a = ap.parse_args()
QUESTION = "\n\nQuestion: in three sentences, say what kinds of material appear above and name two specific topics it covers."
INTRO = "Read the material below, then answer the question at the end.\n\n"
SANITY = ["What is 17*23? Answer with just the number.",
          "Explain in two sentences why the sky is blue.",
          "Write a Python function is_prime(n) that returns True for prime numbers. Code only.",
          "List the first eight prime numbers, separated by commas, and nothing else.",
          "Translate to German: 'The weather is nice today and we will walk to the lake.' Give only the translation."]

def post(path, data, timeout=3600):
    req = urllib.request.Request(a.base + path, json.dumps(data).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)
def get(path, timeout=20):
    with urllib.request.urlopen(a.base + path, timeout=timeout) as r: return r.read().decode("utf-8", "replace")

os.makedirs(a.out, exist_ok=True)
if a.wait:
    t0 = time.monotonic(); ready = False; last = ""
    while time.monotonic() - t0 < a.wait:
        try:
            h = json.loads(get("/health", 5)); last = json.dumps(h)[:300]
            if h.get("status") == "ok" and h.get("loaded", True): ready = True; break
        except Exception as e: last = repr(e)[:200]
        time.sleep(3)
    print(json.dumps({"ready": ready, "waited_s": round(time.monotonic() - t0, 1), "health": last}), flush=True)
    json.dump({"ready": ready, "waited_s": round(time.monotonic() - t0, 1), "health": last}, open(os.path.join(a.out, "ready.json"), "w"))
    if not ready: sys.exit(7)

def chat(text, max_tokens):
    payload = {"model": a.model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "temperature": 0,
               "seed": 42, "stream": True, "stream_options": {"include_usage": True}, "cache_prompt": False,
               "chat_template_kwargs": {"enable_thinking": False}}
    row = {"status": "error", "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(), "prompt_chars": len(text)}
    start = time.monotonic(); t_reason = t_content = None; usage = {}; timing = {}; finish = None; answer = ""; reasoning = ""
    try:
        with post("/v1/chat/completions", payload) as resp:
            for raw in resp:
                if not raw.startswith(b"data:"): continue
                datum = raw[5:].strip()
                if datum == b"[DONE]": break
                d = json.loads(datum); usage = d.get("usage") or usage; timing = d.get("timings") or timing
                for ch in d.get("choices", []):
                    delta = ch.get("delta") or {}; c = delta.get("content") or ""
                    r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if delta.get("tool_calls") and not c: c = " "
                    now = time.monotonic() - start
                    if r and t_reason is None: t_reason = now
                    if c and t_content is None: t_content = now
                    answer += c; reasoning += r; finish = ch.get("finish_reason") or finish
        wall = time.monotonic() - start
        capped = finish == "length"
        status = "ok" if not capped else ("capped_after_answer" if t_content is not None else "capped_no_answer")
        if not usage.get("prompt_tokens") or (t_reason is None and t_content is None):
            status = "error"; row["error"] = "no usage record or no first token"
        full = reasoning + "\x00" + answer
        row.update({"status": status, "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                    "ttft_reasoning_s": t_reason, "ttft_content_s": t_content, "wall_s": round(wall, 3), "finish_reason": finish,
                    "prefill_tps": timing.get("prompt_per_second"), "decode_tps": timing.get("predicted_per_second"),
                    "prompt_ms": timing.get("prompt_ms"), "cache_n": timing.get("cache_n"), "prompt_n": timing.get("prompt_n"),
                    "predicted_n": timing.get("predicted_n"), "predicted_ms": timing.get("predicted_ms"),
                    "draft_n": timing.get("draft_n"), "draft_n_accepted": timing.get("draft_n_accepted"),
                    "reasoning_chars": len(reasoning), "text_sha256": hashlib.sha256(full.encode()).hexdigest(),
                    "answer": answer, "reasoning": reasoning})
        # decode speed from the client's clock too (first visible token to end), for servers whose timings differ
        ct = usage.get("completion_tokens"); t1 = t_content if t_content is not None else t_reason
        if ct and ct > 1 and t1 is not None and wall > t1: row["client_decode_tps"] = round((ct - 1) / (wall - t1), 2)
    except Exception as e:
        row["error"] = repr(e)[:300]; row["wall_s"] = round(time.monotonic() - start, 3)
    return row

bad = 0
if a.sanity:
    # first request after the load: this one pays any first-use cost (kernel compile, cache fill)
    first = chat("Say hi.", 16); first["prompt"] = "Say hi."
    print(json.dumps({"first_request": {k: first.get(k) for k in ("status", "wall_s", "ttft_content_s", "error")}}), flush=True)
    res = []
    for p in SANITY:
        r = chat(p, a.sanity_max_tokens); r["prompt"] = p; res.append(r)
        if r["status"] == "error": bad += 1
        print(json.dumps({"sanity": p[:40], "status": r["status"], "prompt_tokens": r.get("prompt_tokens"), "completion_tokens": r.get("completion_tokens"),
                          "decode_tps": r.get("decode_tps"), "client_decode_tps": r.get("client_decode_tps"), "answer": (r.get("answer") or "")[:120], "error": r.get("error")}), flush=True)
    json.dump({"first_request": first, "sanity": res}, open(os.path.join(a.out, "sanity.json"), "w"), indent=1)

if not a.no_timing:
    corpus = open(a.corpus, encoding="utf-8").read()
    sizes = [int(x) for x in a.sizes.split(",")]
    meta = {"model": a.model, "corpus_sha256": hashlib.sha256(corpus.encode()).hexdigest(), "chars_per_token_assumed": a.cpt,
            "max_tokens": a.max_tokens, "sizes": sizes, "runs": a.runs, "cache_prompt": False, "temperature": 0,
            "started": time.strftime("%FT%TZ", time.gmtime()), "note": a.note}
    rows = []; offset = 0
    def save():
        summary = []
        for t in sizes:
            rs = [r for r in rows if r["target"] == t and r["status"] != "error"]
            med = lambda k: (round(statistics.median([r[k] for r in rs if r.get(k) is not None]), 3) if any(r.get(k) is not None for r in rs) else None)
            summary.append({"target": t, "n": len(rs), "prompt_tokens": med("prompt_tokens"), "first_answer_s": med("ttft_content_s"),
                            "prefill_tps": med("prefill_tps"), "decode_tps": med("decode_tps"), "client_decode_tps": med("client_decode_tps"),
                            "completion_tokens": med("completion_tokens"), "cache_n": med("cache_n"),
                            "draft_n": med("draft_n"), "draft_n_accepted": med("draft_n_accepted"),
                            "capped": sum(r["status"].startswith("capped") for r in rs),
                            "errors": sum(r["status"] == "error" for r in rows if r["target"] == t)})
        json.dump({"meta": meta, "summary": summary, "rows": rows}, open(os.path.join(a.out, "results.json"), "w"), indent=1)
        with open(os.path.join(a.out, "summary.md"), "w") as f:
            f.write(f"# Timing: {a.model}\n\n{a.note}\n\nCold requests, medians of {a.runs} runs, max_tokens {a.max_tokens}, temperature 0, thinking off. "
                    "First answer = first visible token (client clock). Prefill and decode = the server's own timings.\n\n"
                    "| prompt tokens | first answer s | prefill t/s | decode t/s | decode t/s (client clock) | answer tokens | cache_n | drafts offered | drafts kept | capped | errors |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
            for s in summary:
                f.write("| {prompt_tokens} | {first_answer_s} | {prefill_tps} | {decode_tps} | {client_decode_tps} | {completion_tokens} | {cache_n} | {draft_n} | {draft_n_accepted} | {capped} | {errors} |\n".format(**s))
    for target in sizes:
        for run in range(a.runs):
            chars = int((target - 60) * a.cpt)
            if offset + chars > len(corpus): offset = 0
            text = INTRO + corpus[offset:offset + chars] + QUESTION
            offset += chars
            row = chat(text, a.max_tokens); row.update({"target": target, "run": run + 1})
            if row["status"] == "error": bad += 1
            rows.append(row); save()
            print(json.dumps({k: row.get(k) for k in ("target", "run", "status", "prompt_tokens", "ttft_content_s", "prefill_tps", "decode_tps", "client_decode_tps", "completion_tokens", "cache_n", "draft_n", "draft_n_accepted", "error")}), flush=True)
    meta["finished"] = time.strftime("%FT%TZ", time.gmtime()); save()
    print(open(os.path.join(a.out, "summary.md")).read())
for path in ("/metrics", "/props", "/slots"):
    try: open(os.path.join(a.out, "server" + path.replace("/", "-") + ".txt"), "w").write(get(path))
    except Exception as e: pass
sys.exit(1 if bad else 0)
