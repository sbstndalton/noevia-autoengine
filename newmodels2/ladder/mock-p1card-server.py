#!/usr/bin/env python3
"""Fake llama-server for testing the ladder `p1card` step with no GPU (p1card-mock-test.sh starts it through a fake docker).
It says it is the mock (/props "mock_server": "ladder-p1card-mock") and writes every request body to --log, so the test
can check what inspect really sent (temperature, top_p, presence penalty, max_tokens) and what it never sends (top_k, min_p).
usage: mock-p1card-server.py PORT --alias NAME --log FILE [--mode ok|noreason]
  ok        every answer has a reasoning part, then a short answer
  noreason  answers without any reasoning (a model that ignores --reasoning on)
Refuses port 18095 (the live eval server port)."""
import argparse, json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ap = argparse.ArgumentParser(); ap.add_argument("port", type=int); ap.add_argument("--alias", default="mock")
ap.add_argument("--log", required=True); ap.add_argument("--mode", default="ok")
a = ap.parse_args()
if a.port == 18095: print("mock refuses port 18095"); sys.exit(2)
N = {"req": 0, "tok": 0}
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *x): pass
    def send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/health": return self.send(200, json.dumps({"status": "ok"}))
        if p == "/props": return self.send(200, json.dumps({"model_alias": a.alias, "mock_server": "ladder-p1card-mock"}))
        if p in ("/v1/models", "/models"): return self.send(200, json.dumps({"object": "list", "data": [{"id": a.alias, "object": "model"}]}))
        if p == "/metrics":
            m = "llamacpp:prompt_tokens_total %d\nllamacpp:prompt_seconds_total 1\nllamacpp:tokens_predicted_total %d\nllamacpp:tokens_predicted_seconds_total 1\nllamacpp:n_decode_total %d\n" % (N["req"] * 100, N["tok"], N["req"])
            return self.send(200, m, "text/plain")
        self.send(404, "{}")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        with open(a.log, "a") as f: f.write(json.dumps({"path": self.path, "body": body}) + "\n")
        if not self.path.endswith("/chat/completions"): return self.send(404, "{}")
        N["req"] += 1; N["tok"] += 40
        text = json.dumps(body.get("messages", []))
        ans = "\\boxed{1}" if "boxed" in text or "Problem" in text else "ANSWER: A"
        rc = "" if a.mode == "noreason" else "Let me think about this step by step. "
        usage = {"prompt_tokens": len(text) // 4, "completion_tokens": 40, "total_tokens": len(text) // 4 + 40}
        timings = {"prompt_per_second": 1000.0, "predicted_per_second": 50.0, "prompt_n": len(text) // 4, "predicted_n": 40}
        if body.get("stream"):
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Connection", "close"); self.end_headers()
            def ev(d): self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n"); self.wfile.flush()
            base = {"id": "mock", "object": "chat.completion.chunk", "created": int(time.time()), "model": a.alias}
            if rc: ev(dict(base, choices=[{"index": 0, "delta": {"role": "assistant", "reasoning_content": rc}}]))
            ev(dict(base, choices=[{"index": 0, "delta": {"content": ans}}]))
            ev(dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}], usage=usage, timings=timings))
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush(); self.close_connection = True; return
        msg = {"role": "assistant", "content": ans}
        if rc: msg["reasoning_content"] = rc
        out = {"id": "mock-%d" % N["req"], "object": "chat.completion", "created": int(time.time()), "model": a.alias,
               "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}], "usage": usage, "timings": timings}
        self.send(200, json.dumps(out))
print("mock p1card server on 127.0.0.1:%d alias=%s mode=%s" % (a.port, a.alias, a.mode), flush=True)
ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
