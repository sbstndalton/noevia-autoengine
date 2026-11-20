#!/usr/bin/env python3
"""Production-compatibility check for one engine image in router mode (ladder/PRODCHECK.md).
Called by ladder/prodcheck.sh once the router answers /health. Six checks against production's models.ini copy:
 1 fast model loads and answers, 2 thinking, 3 vision, 4 tool call, 5 ~49K-token prompt (TTFT, decode tok/s),
 6 model switching. Writes results.json and summary.md into --out. Exit 0 when the checks ran (pass or fail)."""
import argparse, base64, json, os, struct, time, urllib.request, urllib.error, zlib
ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--cand", required=True); ap.add_argument("--img", required=True)
ap.add_argument("--args", default=""); ap.add_argument("--long-target", type=int, default=48600)
a = ap.parse_args()
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))  # loopback only, never a proxy
LAD = os.path.dirname(os.path.abspath(__file__))
FAST = "gemma-4-E4B-it-qat-UD-Q4_K_XL"
SWITCH = ["Qwen3.5-4B-UD-Q8_K_XL", "Qwen3.5-9B-UD-Q4_K_XL", "gemma-4-12b-it-qat-q4_0", FAST]
os.makedirs(a.out, exist_ok=True)
R = {"cand": a.cand, "img": a.img, "args": a.args, "started": time.strftime("%FT%TZ", time.gmtime()), "checks": {}}
def log(*x): print(time.strftime("%FT%TZ", time.gmtime()), "[prodcheck %s]" % a.cand, *x, flush=True)
def save(): json.dump(R, open(os.path.join(a.out, "results.json"), "w"), indent=1)

def req(path, data=None, timeout=900):
    t0 = time.time()
    r = urllib.request.Request(a.base + path, json.dumps(data).encode() if data is not None else None, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as f: body = f.read().decode("utf-8", "replace"); code = f.status
    except urllib.error.HTTPError as e: body = e.read().decode("utf-8", "replace"); code = e.code
    except Exception as e: return None, {"error": repr(e)[:500]}, time.time() - t0
    try: j = json.loads(body)
    except Exception: j = {"raw": body[:2000]}
    return code, j, time.time() - t0

def chat(model, messages, timeout=900, **kw):
    body = {"model": model, "messages": messages, "temperature": 0, "seed": 42}; body.update(kw)
    code, j, dt = req("/v1/chat/completions", body, timeout)
    out = {"http": code, "wall_s": round(dt, 2)}
    if code == 200 and isinstance(j, dict) and "choices" in j:
        c = j["choices"][0]; m = c.get("message", {})
        out.update({"finish": c.get("finish_reason"), "content": m.get("content"), "reasoning": m.get("reasoning_content"),
                    "tool_calls": m.get("tool_calls"), "usage": j.get("usage"), "timings": j.get("timings")})
    else: out["error"] = json.dumps(j)[:1500]
    return out

def short(o):  # trimmed copy for the record
    o = dict(o)
    for k in ("content", "reasoning"):
        if isinstance(o.get(k), str): o[k + "_chars"] = len(o[k]); o[k] = o[k][:600]
    return o

def check(name, fn):
    log("check", name)
    try: ok, detail = fn()
    except Exception as e: ok, detail = False, {"exception": repr(e)[:800]}
    R["checks"][name] = {"pass": bool(ok), **detail}; save(); log(name, "PASS" if ok else "FAIL")
    return ok

code, models, _ = req("/v1/models", timeout=60)
R["models_list"] = [m.get("id") for m in (models.get("data") or [])] if isinstance(models, dict) else models
save()

def c1():
    o = chat(FAST, [{"role": "user", "content": "What is 17*23? Answer with just the number."}], max_tokens=2048)
    return (o.get("http") == 200 and "391" in (o.get("content") or "")), {"first_request_incl_load_s": o["wall_s"], "resp": short(o)}

def leak(s): return any(t in (s or "") for t in ("<|channel", "<channel|>", "<think>", "</think>", "<|think|>"))
def c2():
    msgs = [{"role": "user", "content": "A farmer has 17 sheep. All but 9 run away. How many sheep are left? Think it through, then give the final number."}]
    d = chat(FAST, msgs, max_tokens=4096)
    e = chat(FAST, msgs, max_tokens=4096, chat_template_kwargs={"enable_thinking": True})
    def good(o): return (o.get("http") == 200 and bool((o.get("reasoning") or "").strip()) and bool((o.get("content") or "").strip())
                         and o.get("finish") == "stop" and not leak(o.get("content")))
    return (good(d) or good(e)), {"default_request_ok": good(d), "enable_thinking_request_ok": good(e),
            "answer_has_9": "9" in ((e.get("content") or "") + (d.get("content") or "")),
            "default": short(d), "enable_thinking": short(e)}

def png(w=128, h=128):
    row = b"\x00" + b"".join((b"\xff\x00\x00" if x < w // 2 else b"\x00\x00\xff") for x in range(w))
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(row * h)) + ch(b"IEND", b"")
def c3():
    p = png(); open(os.path.join(a.out, "test-red-blue.png"), "wb").write(p)
    url = "data:image/png;base64," + base64.b64encode(p).decode()
    o = chat(FAST, [{"role": "user", "content": [
        {"type": "text", "text": "This image is split into a left half and a right half, each a solid color. Name the color of each half."},
        {"type": "image_url", "image_url": {"url": url}}]}], max_tokens=2048)
    t = (o.get("content") or "").lower()
    return (o.get("http") == 200 and "red" in t and "blue" in t), {"resp": short(o)}

def c4():
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
              "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}}, "required": ["city"]}}}]
    o = chat(FAST, [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}], tools=tools, tool_choice="auto", max_tokens=2048)
    tc = o.get("tool_calls") or []; ok = False; args = None
    if tc:
        f = tc[0].get("function", {})
        try: args = json.loads(f.get("arguments") or "{}")
        except Exception: args = f.get("arguments")
        ok = f.get("name") == "get_weather" and isinstance(args, dict) and "paris" in str(args.get("city", "")).lower()
    return (o.get("http") == 200 and ok), {"parsed_args": args, "resp": short(o)}

def c5():
    corpus = open(os.path.join(LAD, "ctx-corpus.txt"), encoding="utf-8").read()
    intro = "Read the material below, then answer the question at the end.\n\n"
    q = "\n\nQuestion: in three sentences, say what kinds of material appear above and name two specific topics it covers."
    # characters per token from usage.prompt_tokens of two 1-token requests (no material, and the first 60K characters of the long prompt's own region)
    base = chat(FAST, [{"role": "user", "content": intro + q}], max_tokens=1, cache_prompt=False)
    probe = chat(FAST, [{"role": "user", "content": intro + corpus[200000:260000] + q}], max_tokens=1, cache_prompt=False)  # same region as the long prompt
    ov = base["usage"]["prompt_tokens"]; cpt = 60000 / (probe["usage"]["prompt_tokens"] - ov)
    target = a.long_target; tries = []
    for attempt in range(3):
        n = int((target - ov) * cpt)
        body = {"model": FAST, "messages": [{"role": "user", "content": intro + corpus[200000:200000 + n] + q}], "temperature": 0, "seed": 42,
                "max_tokens": 256, "cache_prompt": False, "stream": True, "stream_options": {"include_usage": True}}
        t0 = time.time(); first_any = first_content = None; timings = usage = None; err = None; content = ""; reasoning = ""; finish = None
        try:
            r = urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=3600) as f:
                for line in f:
                    line = line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"): continue
                    d = line[5:].strip()
                    if d == "[DONE]": break
                    j = json.loads(d)
                    if j.get("timings"): timings = j["timings"]
                    if j.get("usage"): usage = j["usage"]
                    for c in j.get("choices") or []:
                        dl = c.get("delta") or {}
                        if c.get("finish_reason"): finish = c["finish_reason"]
                        if dl.get("reasoning_content"):
                            reasoning += dl["reasoning_content"]; first_any = first_any or time.time() - t0
                        if dl.get("content"):
                            content += dl["content"]; first_any = first_any or time.time() - t0; first_content = first_content or time.time() - t0
        except urllib.error.HTTPError as e: err = "HTTP %s %s" % (e.code, e.read().decode("utf-8", "replace")[:800])
        except Exception as e: err = repr(e)[:800]
        row = {"target": target, "chars": n, "wall_s": round(time.time() - t0, 2), "ttft_any_s": first_any and round(first_any, 2),
               "ttft_content_s": first_content and round(first_content, 2), "timings": timings, "usage": usage, "finish": finish,
               "content": content[:500], "reasoning_chars": len(reasoning), "error": err}
        tries.append(row); log("long", json.dumps(row)[:400])
        if err and ("context" in err.lower() or "exceed" in err.lower()): target -= 800; continue
        break
    last = tries[-1]; t = last.get("timings") or {}
    res = {"prompt_tokens": t.get("prompt_n") or (last.get("usage") or {}).get("prompt_tokens"), "ttft_any_s": last["ttft_any_s"],
           "ttft_content_s": last["ttft_content_s"], "prefill_tps": t.get("prompt_per_second") and round(t["prompt_per_second"], 1),
           "decode_tps": t.get("predicted_per_second") and round(t["predicted_per_second"], 2), "decode_n": t.get("predicted_n"),
           "chars_per_token": round(cpt, 3), "tries": tries}
    ok = last["error"] is None and last["ttft_any_s"] is not None and bool((last["content"] or "").strip() or last["reasoning_chars"])
    return ok, res

def c6():
    seq = []; ok = True
    for m in SWITCH:
        o = chat(m, [{"role": "user", "content": "Say hello in one short sentence."}], max_tokens=1024)
        good = o.get("http") == 200 and bool((o.get("content") or "").strip() or (o.get("reasoning") or "").strip())
        ok = ok and good; seq.append({"model": m, "ok": good, "wall_s_incl_load": o["wall_s"], "resp": short(o)}); log("switch", m, good, o["wall_s"])
    code, ms, _ = req("/v1/models", timeout=60)
    st = [{"id": x.get("id"), "status": x.get("status")} for x in (ms.get("data") or [])] if isinstance(ms, dict) else ms
    return ok, {"sequence": seq, "models_after": st}

for n, f in [("1_fast_model", c1), ("2_thinking", c2), ("3_vision", c3), ("4_tool_call", c4), ("5_long_49k", c5), ("6_switching", c6)]:
    check(n, f)
R["finished"] = time.strftime("%FT%TZ", time.gmtime()); save()
C = R["checks"]
def g(n, k, d=None): return C.get(n, {}).get(k, d)
def resp(n): return g(n, "resp", {}) or {}
def pf(n): return "PASS" if g(n, "pass") else "FAIL"
L = ["# prodcheck: %s" % a.cand, "", "Image: `%s`" % a.img, "", "Server args: `%s`" % a.args, "",
     "Run %s to %s, GPU1 only, router mode, production models.ini copy (ladder/prodcheck/models.ini)." % (R["started"], R["finished"]), "",
     "| Check | Result | Notes |", "|---|---|---|"]
L.append("| 1 fast model (gemma-4-E4B QAT) loads and answers | %s | first request incl. load %s s; answer %r |" % (pf("1_fast_model"), g("1_fast_model", "first_request_incl_load_s"), (resp("1_fast_model").get("content") or resp("1_fast_model").get("error") or g("1_fast_model", "exception") or "")[:200]))
L.append("| 2 thinking | %s | default request ok: %s; enable_thinking request ok: %s; reasoning chars %s / %s; finish %s / %s |" % (pf("2_thinking"), g("2_thinking", "default_request_ok"), g("2_thinking", "enable_thinking_request_ok"), (g("2_thinking", "default", {}) or {}).get("reasoning_chars"), (g("2_thinking", "enable_thinking", {}) or {}).get("reasoning_chars"), (g("2_thinking", "default", {}) or {}).get("finish"), (g("2_thinking", "enable_thinking", {}) or {}).get("finish")))
L.append("| 3 vision (mmproj-BF16) | %s | %r |" % (pf("3_vision"), (resp("3_vision").get("content") or resp("3_vision").get("error") or g("3_vision", "exception") or "")[:200]))
L.append("| 4 tool call | %s | parsed args %s |" % (pf("4_tool_call"), g("4_tool_call", "exception") or json.dumps(g("4_tool_call", "parsed_args"))))
L.append("| 5 long prompt | %s | %s prompt tokens; first token %s s (first visible %s s); prefill %s tok/s; decode %s tok/s |" % (pf("5_long_49k"), g("5_long_49k", "prompt_tokens"), g("5_long_49k", "ttft_any_s"), g("5_long_49k", "ttft_content_s"), g("5_long_49k", "prefill_tps"), g("5_long_49k", "decode_tps")))
L.append("| 6 model switching | %s | %s |" % (pf("6_switching"), g("6_switching", "exception") or "; ".join("%s %s %ss" % (s["model"], "ok" if s["ok"] else "FAIL", s["wall_s_incl_load"]) for s in (g("6_switching", "sequence") or []))))
L += ["", "Models listed by the router: %s" % ", ".join(map(str, R.get("models_list") or [])), "", "Full responses: results.json. Server log: server.log."]
open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L) + "\n")
log("done", sum(1 for v in C.values() if v["pass"]), "of", len(C), "passed")
