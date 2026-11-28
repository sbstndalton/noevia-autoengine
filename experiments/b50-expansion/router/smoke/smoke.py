#!/usr/bin/env python3
"""Measured router smoke (synthetic prompts only): dense -> Strata -> dense through ONE endpoint.
usage: smoke.py PORT OUT.json MODEL [MODEL ...]   For each model in order: a cold request (includes the swap) and a warm
one, both streamed; records wall TTFT (first content or reasoning delta), decode chunk rate, the router's swap timing."""
import http.client, json, sys, time

PORT, OUT, MODELS = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
PROMPTS = ["Write a short synthetic product description for a fictional blue teapot. Two sentences.",
           "List five made-up city names for a fantasy map, comma separated."]


def stream(model, prompt, max_tokens=128):
    body = {"model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0, "seed": 1,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": prompt}]}
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=1800)
    t0 = time.monotonic()
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    t_hdr = time.monotonic() - t0
    if r.status != 200:
        return {"model": model, "status": r.status, "error": r.read().decode()[:500]}
    first = last = None; n = 0; text = ""; reasoning = ""; usage = None; timings = None
    while True:
        line = r.readline()
        if not line:
            break
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        d = json.loads(line[6:])
        usage = d.get("usage") or usage; timings = d.get("timings") or timings
        for ch in d.get("choices") or []:
            delta = ch.get("delta") or {}
            piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
            if piece:
                t = time.monotonic(); first = first or t; last = t; n += 1
                text += delta.get("content") or ""; reasoning += delta.get("reasoning_content") or ""
    c.close()
    out = {"model": model, "status": 200, "headers_s": round(t_hdr, 2), "ttft_s": round(first - t0, 2) if first else None,
           "total_s": round(time.monotonic() - t0, 2), "chunks": n, "text_head": text[:120], "reasoning_chars": len(reasoning)}
    if first and last and last > first and n > 1:
        out["chunk_rate_per_s"] = round((n - 1) / (last - first), 1)
    if usage:
        out["completion_tokens"] = usage.get("completion_tokens")
        if first and last and last > first and usage.get("completion_tokens"):
            out["decode_tok_s_wall"] = round((usage["completion_tokens"] - 1) / (last - first), 1)
    if timings:
        out["server_decode_tok_s"] = round(timings.get("predicted_per_second") or 0, 1)
        out["server_prompt_tok_s"] = round(timings.get("prompt_per_second") or 0, 1)
    return out


def status():
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=30); c.request("GET", "/router/status")
    s = json.loads(c.getresponse().read()); c.close(); return s


res = []
for i, m in enumerate(MODELS):
    cold = stream(m, PROMPTS[0]); cold["phase"] = f"{i}:cold"
    sw = [h for h in status()["history"] if h.get("kind") == "swap"]
    if sw and sw[-1].get("to") == m:
        cold["swap"] = sw[-1]
    print(json.dumps(cold), flush=True); res.append(cold)
    if cold.get("status") != 200:
        break
    warm = stream(m, PROMPTS[1]); warm["phase"] = f"{i}:warm"
    print(json.dumps(warm), flush=True); res.append(warm)
json.dump({"results": res, "router_status": status()}, open(OUT, "w"), indent=1)
ok = all(r.get("status") == 200 and r.get("ttft_s") is not None for r in res) and len(res) == 2 * len(MODELS)
print("SMOKE", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
