#!/usr/bin/env python3
"""Tiny fake llama-server for testing stream-timing.py without a GPU. usage: mock-server.py PORT
Every third request is cut off at the cap with no answer; others reason first, then answer."""
import json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
N = {"n": 0}
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            out = json.dumps({"tokens": [0] * (len(body["content"]) // 4)}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out); return
        N["n"] += 1; capped = N["n"] % 3 == 0
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        def ev(d): self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n"); self.wfile.flush()
        time.sleep(0.05)
        for _ in range(5): ev({"choices": [{"delta": {"reasoning_content": "thinking about it "}}]})
        if not capped:
            time.sleep(0.05)
            for _ in range(5): ev({"choices": [{"delta": {"content": "an answer here "}}]})
        ev({"choices": [{"delta": {}, "finish_reason": "length" if capped else "stop"}]})
        ev({"choices": [], "usage": {"prompt_tokens": len(body["messages"][0]["content"]) // 4, "completion_tokens": 40},
            "timings": {"prompt_per_second": 1000.0, "predicted_per_second": 50.0, "prompt_ms": 12.0, "cache_n": 0}})
        self.wfile.write(b"data: [DONE]\n\n")
HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
