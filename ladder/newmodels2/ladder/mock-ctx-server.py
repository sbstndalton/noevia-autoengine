#!/usr/bin/env python3
"""Fake llama-server for testing the ladder `ctx` step with no GPU. It says it is the mock: /props carries
"mock_server": "ladder-ctx-mock", and ctx-test.py refuses a mock where a real server is expected and the reverse.
usage: mock-ctx-server.py PORT --n-ctx N --alias NAME [--mode ok|miss|capped|think|die|slow|notmock|wrongctx] [--kv gpu|ram] [--load fail|oom|oom-unless-ram]
  ok       answers every needle            miss     leaves three needles out
  capped   reasons, then hits the cap with no answer     think   reasons, then answers
  die      drops the connection mid-request and exits (with an out-of-memory line when --load oom-on-die)
  slow     never answers (deadline test)   notmock  does not identify itself     wrongctx  reports half the context
  --load fail            exits at once (server that does not start)
  --load oom             prints the engine's out-of-memory line and exits
  --load oom-unless-ram  the same, unless --kv ram (KV-in-RAM retry test)
  --load oom-on-die      with --mode die: print the out-of-memory line before dying, unless --kv ram (then answers)
Refuses port 18095 (the live eval server port)."""
import argparse, json, re, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ap = argparse.ArgumentParser(); ap.add_argument("port", type=int); ap.add_argument("--n-ctx", type=int, required=True)
ap.add_argument("--alias", default="mock"); ap.add_argument("--mode", default="ok"); ap.add_argument("--kv", default="gpu"); ap.add_argument("--load", default="ok")
a = ap.parse_args()
OOM = "E ggml_backend_buft_alloc_buffer_n_default: failed to allocate SYCL0 buffer of size 13871872000  (MOCK)"
if a.port == 18095: print("mock refuses port 18095"); sys.exit(2)
if a.load == "fail": print("E srv    load_model: failed to load model (MOCK)"); sys.exit(1)
if a.load == "oom" or (a.load == "oom-unless-ram" and a.kv != "ram"): print(OOM, flush=True); sys.exit(1)
mode = a.mode
if a.load == "oom-on-die" and a.kv == "ram": mode = "ok"
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def js(self, o):
        b = json.dumps(o).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/health": return self.js({"status": "ok"})
        if self.path == "/props":
            p = {"model_alias": a.alias, "default_generation_settings": {"n_ctx": a.n_ctx // 2 if mode == "wrongctx" else a.n_ctx}}
            if mode != "notmock": p["mock_server"] = "ladder-ctx-mock"
            return self.js(p)
        self.send_response(404); self.end_headers()
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize": return self.js({"tokens": [0] * (len(body["content"]) // 4)})
        text = body["messages"][0]["content"]; found = re.findall(r"vault code for Project (\w+) is (\d{6})", text)
        if mode == "slow": time.sleep(3600); return
        if mode == "die":
            time.sleep(0.5)
            if a.load == "oom-on-die": print(OOM, flush=True)
            import os; os._exit(1)
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        def ev(d): self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n"); self.wfile.flush()
        time.sleep(0.2); fin = "stop"
        if mode in ("think", "capped"):
            for _ in range(5): ev({"choices": [{"delta": {"reasoning_content": "looking for vault codes "}}]})
        if mode == "capped": fin = "length"
        else:
            if mode == "miss": found = found[:-3]
            time.sleep(0.1); ans = json.dumps({"Project " + n: c for n, c in found}, indent=1)
            for i in range(0, len(ans), 40): ev({"choices": [{"delta": {"content": ans[i:i + 40]}}]})
        ev({"choices": [{"delta": {}, "finish_reason": fin}]})
        ev({"choices": [], "usage": {"prompt_tokens": len(text) // 4 + 12, "completion_tokens": 160},
            "timings": {"prompt_n": len(text) // 4 + 12, "prompt_per_second": 2000.0, "predicted_per_second": 40.0, "prompt_ms": 1.0, "cache_n": 0, "predicted_n": 160}})
        self.wfile.write(b"data: [DONE]\n\n")
print("mock ctx server on 127.0.0.1:%d n_ctx=%d mode=%s kv=%s" % (a.port, a.n_ctx, mode, a.kv), flush=True)
ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
