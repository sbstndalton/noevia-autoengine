#!/usr/bin/env python3
"""Fake llama-server for testing the mtptune step without a GPU. usage: mock-mtp-server.py PORT DEPTH MODE
DEPTH 0 = no drafting. MODE = none | greedy | probabilistic. It reports speeds and draft counters that depend on
the depth, and a text that depends only on the prompt (so texts match across arms at temperature 0).
Test switches (environment):
  MOCK_MISMATCH_DEPTH=N   at draft depth N, temperature 0, change one word of every second text
  MOCK_FLAT=1             every depth is as fast as no drafting (the verdict must be "no drafting")
  MOCK_UNSTABLE_BASE=1    no-drafting text changes from one server start to the next (the control must catch it)
  MOCK_FAIL_DEPTH=N       the server for draft depth N exits at once (0 = the no-drafting baseline)
/health answers {"status":"ok","mock":true}; mtp-tune.sh in mock mode accepts only a server that says "mock".
"""
import hashlib, json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
PORT, DEPTH, MODE = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
if os.environ.get("MOCK_FAIL_DEPTH") == str(DEPTH): sys.exit(3)
ACC = [0.90, 0.76, 0.61, 0.47, 0.35, 0.25, 0.2, 0.15]
TPS0 = {0: 50.0, 1: 58.0, 2: 63.0, 3: 61.0, 4: 55.0}          # temperature 0
TPSS = {"greedy": {1: 52.0, 2: 52.5, 3: 49.0, 4: 45.0}, "probabilistic": {1: 56.0, 2: 60.0, 3: 59.0, 4: 54.0}}
WORDS = "the model reads text and then writes a long plain report about each part in order with care".split()
C = {"n": 0, "draft": 0, "acc": 0, "steps": 0, "pos": [0] * max(DEPTH, 0)}
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, body, ctype="application/json"):
        out = body if isinstance(body, bytes) else body.encode()
        self.send_response(200); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
    def do_GET(self):
        if self.path == "/health": return self._send(json.dumps({"status": "ok", "mock": True}))
        if self.path == "/metrics":
            m = (f"llamacpp:spec_decode_num_draft_tokens_total {C['draft']}\nllamacpp:spec_decode_num_accepted_tokens_total {C['acc']}\n"
                 f"llamacpp:spec_decode_num_drafts_total {C['steps']}\n")
            if C["steps"]: m += "".join(f'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="{i}"}} {v}\n' for i, v in enumerate(C["pos"]))
            return self._send(m, "text/plain")
        self.send_response(404); self.end_headers()
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize": return self._send(json.dumps({"tokens": [0] * (len(body["content"]) // 4)}))
        C["n"] += 1
        prompt = body["messages"][0]["content"]; n = int(body.get("max_tokens", 64)); temp = float(body.get("temperature", 0))
        ptok = len(prompt) // 4
        seed = hashlib.sha256((prompt + (f"|t{temp}|{DEPTH}|{MODE}" if temp > 0 else "")).encode()).digest()
        toks = [WORDS[seed[i % 32] % len(WORDS)] + " " for i in range(n)]
        if temp == 0 and DEPTH > 0 and os.environ.get("MOCK_MISMATCH_DEPTH") == str(DEPTH) and C["n"] % 2 == 0: toks[n // 2] = "DIFFERENT "
        if temp == 0 and DEPTH == 0 and os.environ.get("MOCK_UNSTABLE_BASE") == "1": toks[n // 3] = f"pid{os.getpid()} "
        if DEPTH == 0 or os.environ.get("MOCK_FLAT") == "1": tps = TPS0[0]
        elif temp == 0: tps = TPS0.get(DEPTH, 50.0)
        else: tps = TPSS.get(MODE, TPSS["greedy"]).get(DEPTH, 50.0)
        tps *= (0.95 if ptok > 2500 else 1.0) * (1 + 0.004 * (C["n"] % 3))
        timings = {"prompt_per_second": 8000.0, "prompt_ms": ptok / 8.0, "cache_n": 0, "predicted_n": n, "predicted_ms": n / tps * 1000, "predicted_per_second": tps}
        if DEPTH > 0 and n > 16:
            acc = [a * (0.8 if temp > 0 and MODE == "greedy" else 1.0) for a in ACC[:DEPTH]]
            per_step = sum(acc); steps = int(n / (1 + per_step)); pos = [int(steps * a) for a in acc]
            C["steps"] += steps; C["draft"] += steps * DEPTH; C["acc"] += sum(pos)
            for i, v in enumerate(pos): C["pos"][i] += v
            timings.update({"draft_n": steps * DEPTH, "draft_n_accepted": sum(pos)})
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        def ev(d): self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n"); self.wfile.flush()
        time.sleep(0.01)
        for t in toks: ev({"choices": [{"delta": {"content": t}}]})
        ev({"choices": [{"delta": {}, "finish_reason": "length"}]})
        ev({"choices": [], "usage": {"prompt_tokens": ptok, "completion_tokens": n}, "timings": timings})
        self.wfile.write(b"data: [DONE]\n\n")
HTTPServer(("127.0.0.1", PORT), H).serve_forever()
