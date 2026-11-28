"""Fake llama-server: /health, /completion (timings + top logprobs), /v1/chat/completions (smoke answers)."""
import http.server, json, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from ae import quality
PORT, TG = int(sys.argv[1]), float(sys.argv[2])
ANS = ["391", "29", "2, 3, 5, 7, 11", "enigneotua", '{"name": "QA-Tester", "count": 3}', "30", "RED BLUE GREEN", "Au", "Yes", "210"]
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, o):
        b = json.dumps(o).encode(); self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self._send({"status": "ok"})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/completion":
            n = body["n_predict"]; seed = sum(map(ord, body["prompt"][:50]))
            pr = [{"id": (seed + i) % 50, "token": "t", "logprob": -0.1, "top_logprobs": [
                {"id": (seed + i) % 50, "token": "t", "logprob": -0.1}, {"id": 99, "token": "z", "logprob": -2.5}]} for i in range(n)]
            self._send({"content": "QA essay text. " * 20, "completion_probabilities": pr if body.get("n_probs") else None,
                        "timings": {"predicted_per_second": TG, "prompt_per_second": 1000.0, "prompt_n": 4000}})
        elif body.get("stream"):
            q = body["messages"][0]["content"]
            smoke = [s[0] for s in quality.SMOKE]
            n = body.get("max_tokens", 16)
            toks = [ANS[smoke.index(q)]] if q in smoke else [f"w{(sum(map(ord, q[:40])) + i) % 50} " for i in range(n)]
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for t in toks:
                ch = {"delta": {"content": t}}
                if body.get("logprobs"):
                    ch["logprobs"] = {"content": [{"token": t, "logprob": -0.1, "top_logprobs": [
                        {"token": t, "logprob": -0.1}, {"token": "zz", "logprob": -2.5}]}]}
                self.wfile.write(b"data: " + json.dumps({"choices": [ch]}).encode() + b"\n\n"); self.wfile.flush()
                import time; time.sleep(1.0 / TG)
            u = {"choices": [], "usage": {"prompt_tokens": len(q) // 4 + 5, "completion_tokens": len(toks)},
                 "timings": {"predicted_per_second": TG}}
            self.wfile.write(b"data: " + json.dumps(u).encode() + b"\n\ndata: [DONE]\n\n"); self.wfile.flush()
        else:
            q = body["messages"][0]["content"]; smoke = [s[0] for s in quality.SMOKE]
            if q in smoke:
                self._send({"choices": [{"message": {"content": ANS[smoke.index(q)]}}]})
                return
            n = body.get("max_tokens", 16)
            toks = [f"w{(sum(map(ord, q[:40])) + i) % 50} " for i in range(n)]
            ch = {"message": {"content": "".join(toks)}}
            if body.get("logprobs"):
                ch["logprobs"] = {"content": [{"token": t, "logprob": -0.1, "top_logprobs": [
                    {"token": t, "logprob": -0.1}, {"token": "zz", "logprob": -2.5}]} for t in toks]}
            self._send({"choices": [ch], "usage": {"prompt_tokens": len(q) // 4 + 5, "completion_tokens": n}})
http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
