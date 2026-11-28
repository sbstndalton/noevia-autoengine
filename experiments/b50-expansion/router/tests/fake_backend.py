#!/usr/bin/env python3
"""A fake OpenAI-compatible backend for the router's tests: /health is 503 for --delay seconds, then ok;
/v1/chat/completions answers "<name>: <last user message>" (streamed word by word with stream=true)."""
import argparse, json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int); ap.add_argument("--name"); ap.add_argument("--delay", type=float, default=0)
ap.add_argument("--exit-after", type=float, default=0, help="exit with code 3 after this many seconds (a crashing engine)")
ap.add_argument("--slow", type=float, default=0, help="seconds between streamed chunks")
a = ap.parse_args(); T0 = time.monotonic()
if a.exit_after:
    import threading, os
    threading.Timer(a.exit_after, lambda: os._exit(3)).start()

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *x): pass
    def _j(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/health":
            return self._j(200, {"status": "ok", "name": a.name}) if time.monotonic() - T0 >= a.delay else self._j(503, {"status": "loading"})
        self._j(404, {})
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = f"{a.name}: {req['messages'][-1]['content']} (model={req.get('model')})"
        if not req.get("stream"):
            return self._j(200, {"object": "chat.completion", "model": a.name, "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]})
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Connection", "close"); self.end_headers()
        for w in text.split(" "):
            self.wfile.write(b"data: " + json.dumps({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": w + " "}}]}).encode() + b"\n\n"); self.wfile.flush()
            if a.slow: time.sleep(a.slow)
        self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush(); self.close_connection = True

ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
