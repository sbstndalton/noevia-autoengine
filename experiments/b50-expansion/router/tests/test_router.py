"""Router tests against fake backends (no GPU, no docker). python3 -m unittest discover -s tests -v"""
import http.client, json, os, socket, subprocess, sys, tempfile, threading, time, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PY = sys.executable
STRATA_PY = Path.home() / "noevia-work/strata/venv/bin/python"
STRATA_SRV = Path.home() / "noevia-work/strata/Strata/sycl/serve/server_intel.py"


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def alive(pid):
    try:
        os.kill(pid, 0); return True
    except ProcessLookupError:
        return False


def port_open(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


class RouterCase(unittest.TestCase):
    extra_models = ""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); d = Path(self.tmp.name)
        self.port = free_port(); self.pa, self.pb, self.pc = free_port(), free_port(), free_port()
        fb = f"{PY} {HERE / 'fake_backend.py'}"
        cfg = f'''
[router]
host = "127.0.0.1"
port = {self.port}
[defaults]
ready_timeout = 20
stop_timeout = 5
[[models]]
name = "dense-a"
engine = "llamacpp"
aliases = ["a"]
cmd = "exec {fb} --port {self.pa} --name A --delay 0.5"
proxy = "http://127.0.0.1:{self.pa}"
health_expect = '"ok"'
[[models]]
name = "moe-b"
engine = "strata"
upstream_model = "upstream-b"
cmd = "exec {fb} --port {self.pb} --name B --delay 1 --slow 0.05"
proxy = "http://127.0.0.1:{self.pb}"
[[models]]
name = "broken"
engine = "llamacpp"
cmd = "exec {fb} --port {self.pc} --name C --delay 999 --exit-after 0.5"
proxy = "http://127.0.0.1:{self.pc}"
[[models]]
name = "short-ttl"
engine = "llamacpp"
ttl = 2
cmd = "exec {fb} --port {self.pc} --name D"
proxy = "http://127.0.0.1:{self.pc}"
[[models]]
name = "disabled"
engine = "strata"
enabled = false
cmd = "false"
proxy = "http://127.0.0.1:1"
''' + self.extra_models
        (d / "r.toml").write_text(cfg)
        self.logdir = d / "logs"
        self.proc = subprocess.Popen([PY, str(ROOT / "router.py"), "--config", str(d / "r.toml"), "--logdir", str(self.logdir)],
                                     stderr=(errf := open(d / "router.err", "w")))
        self.errf = errf
        for _ in range(100):
            if port_open(self.port): break
            time.sleep(0.05)

    def tearDown(self):
        self.proc.terminate(); self.proc.wait(30); self.errf.close()
        for p in (self.pa, self.pb, self.pc):
            self.assertFalse(port_open(p), f"backend on {p} left running after router stop")
        self.tmp.cleanup()

    def req(self, method, path, body=None, timeout=60):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        c.request(method, path, body=json.dumps(body) if body is not None else None, headers={"Content-Type": "application/json"})
        r = c.getresponse(); data = r.read(); c.close()
        return r.status, data

    def chat(self, model, text="hi", stream=False):
        s, d = self.req("POST", "/v1/chat/completions", {"model": model, "stream": stream, "messages": [{"role": "user", "content": text}]})
        return s, d.decode()

    def status(self):
        return json.loads(self.req("GET", "/router/status")[1])


class TestRouting(RouterCase):
    def test_models_list_excludes_disabled(self):
        s, d = self.req("GET", "/v1/models"); ids = [m["id"] for m in json.loads(d)["data"]]
        self.assertEqual(s, 200); self.assertIn("dense-a", ids); self.assertIn("a", ids); self.assertNotIn("disabled", ids)

    def test_unknown_model_404(self):
        s, d = self.chat("nope"); self.assertEqual(s, 404); self.assertIn("model_not_found", d)

    def test_route_alias_and_swap(self):
        s, d = self.chat("a", "one"); self.assertEqual(s, 200); self.assertIn("A: one", d)
        self.assertTrue(port_open(self.pa))
        s, d = self.chat("moe-b", "two"); self.assertEqual(s, 200); self.assertIn("B: two", d)
        self.assertIn("model=upstream-b", d)               # upstream_model rewrite
        self.assertFalse(port_open(self.pa), "previous backend still up after swap")
        s, d = self.chat("dense-a", "three"); self.assertIn("A: three", d); self.assertFalse(port_open(self.pb))
        swaps = [h for h in self.status()["history"] if h["kind"] == "swap"]
        self.assertEqual([(h["from"], h["to"]) for h in swaps], [(None, "dense-a"), ("dense-a", "moe-b"), ("moe-b", "dense-a")])
        self.assertTrue(all("ready_s" in h and "total_s" in h for h in swaps))
        self.assertTrue((self.logdir / "router-events.jsonl").read_text().count('"swap"') == 3)

    def test_no_swap_for_same_model(self):
        self.chat("dense-a"); self.chat("dense-a"); self.chat("a")
        self.assertEqual(len([h for h in self.status()["history"] if h["kind"] == "swap"]), 1)

    def test_streaming_passthrough(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request("POST", "/v1/chat/completions", json.dumps({"model": "moe-b", "stream": True, "messages": [{"role": "user", "content": "x y z"}]}),
                  {"Content-Type": "application/json"})
        r = c.getresponse(); self.assertEqual(r.status, 200); self.assertEqual(r.getheader("Content-Type"), "text/event-stream")
        t_first, chunks = None, []
        t0 = time.monotonic()
        while True:
            line = r.readline()
            if not line: break
            if line.startswith(b"data: "):
                t_first = t_first or time.monotonic(); chunks.append(line)
        total = time.monotonic() - t0
        self.assertEqual(chunks[-1].strip(), b"data: [DONE]")
        text = "".join(json.loads(l[6:])["choices"][0]["delta"]["content"] for l in chunks[:-1])
        self.assertIn("B: x y z", text)
        self.assertLess(t_first - t0, total - 0.15, "first chunk was not forwarded before the stream ended")

    def test_failed_start_is_503_and_router_recovers(self):
        self.chat("dense-a")
        s, d = self.chat("broken"); self.assertEqual(s, 503); self.assertIn("exited", d)
        self.assertIsNone(self.status()["loaded"])
        s, d = self.chat("dense-a"); self.assertEqual(s, 200)

    def test_swap_waits_for_inflight_stream(self):
        out = {}
        def long():
            out["b"] = self.chat("moe-b", " ".join(["w"] * 40), stream=True)   # ~2 s of chunks
        t = threading.Thread(target=long); t.start(); time.sleep(1.6)       # B is loaded and streaming
        s, d = self.chat("dense-a", "after"); t.join()
        self.assertEqual(out["b"][0], 200); self.assertIn("[DONE]", out["b"][1]); self.assertIn("A: after", d)

    def test_concurrent_mixed_requests_all_answered(self):
        res = []
        def go(m, i): res.append((m, self.chat(m, f"q{i}")))
        ts = [threading.Thread(target=go, args=(["dense-a", "moe-b"][i % 2], i)) for i in range(6)]
        [t.start() for t in ts]; [t.join() for t in ts]
        self.assertEqual(len(res), 6)
        for m, (s, d) in res:
            self.assertEqual(s, 200); self.assertIn(("A: " if m == "dense-a" else "B: "), d)

    def test_unload_and_ttl(self):
        self.chat("dense-a"); s, d = self.req("POST", "/router/unload", {})
        self.assertEqual(json.loads(d)["unloaded"], "dense-a"); self.assertFalse(port_open(self.pa))
        self.chat("short-ttl"); self.assertTrue(port_open(self.pc)); time.sleep(4.5)
        self.assertIsNone(self.status()["loaded"]); self.assertFalse(port_open(self.pc))

    def test_router_sigterm_stops_backend(self):
        self.chat("dense-a"); self.assertTrue(port_open(self.pa))
        self.proc.terminate(); self.proc.wait(30); self.assertFalse(port_open(self.pa))

    def test_refuses_non_loopback(self):
        r = subprocess.run([PY, str(ROOT / "router.py"), "--config", str(Path(self.tmp.name) / "r.toml"), "--host", "0.0.0.0", "--port", str(free_port())],
                           capture_output=True, text=True, timeout=20)
        self.assertNotEqual(r.returncode, 0); self.assertIn("loopback", r.stderr)


@unittest.skipUnless(STRATA_PY.exists() and STRATA_SRV.exists(), "Strata venv/checkout not here")
class TestStrataServerMock(RouterCase):
    """The real Strata OpenAI server (sycl/serve/server_intel.py) with its mock engine as a backend: no GPU."""
    def setUp(self):
        self.ps = free_port()
        self.extra_models = f'''
[[models]]
name = "strata-mock"
engine = "strata"
cmd = "exec {STRATA_PY} {STRATA_SRV} --engine mock --host 127.0.0.1 --port {self.ps} --offline"
proxy = "http://127.0.0.1:{self.ps}"
health_expect = '"status": "ok"'
'''
        super().setUp()

    def tearDown(self):
        super().tearDown(); self.assertFalse(port_open(self.ps))

    def test_strata_mock_stream_and_swap(self):
        s, d = self.chat("strata-mock", "hello", stream=True); self.assertEqual(s, 200)
        self.assertIn("chat.completion.chunk", d); self.assertIn("[DONE]", d)
        s, d = self.chat("strata-mock", "hello"); self.assertIn("Hello from the mock engine", d)
        s, d = self.chat("dense-a", "x"); self.assertEqual(s, 200); self.assertFalse(port_open(self.ps))


if __name__ == "__main__":
    unittest.main()
