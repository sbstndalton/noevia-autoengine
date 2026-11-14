"""b50live tests: fake OpenAI/llama-server, no GPU (run: ~/bin/devrun python3 -m unittest tests.test_live_test)."""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, ROOT)
import live_test as lt  # noqa: E402
import live_launch as ll  # noqa: E402


class Fake(ThreadingHTTPServer):
    def __init__(self, n_ctx=4096, tool_mode="ok", delay=0.0, slot_ok=True, answer_needles=True):
        super().__init__(("127.0.0.1", 0), H)
        self.n_ctx, self.tool_mode, self.delay, self.slot_ok, self.answer_needles = n_ctx, tool_mode, delay, slot_ok, answer_needles
        self.requests, self.slot_calls = [], []
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def base(self):
        return f"http://127.0.0.1:{self.server_address[1]}"


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            self._send({"status": "ok"})
        elif self.path == "/props":
            self._send({"model_path": "/m/x/Fake.gguf", "default_generation_settings": {"n_ctx": self.server.n_ctx}})
        else:
            self._send({}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        s = self.server
        if self.path == "/tokenize":
            self._send({"tokens": list(range(len(body["content"].split()) + len(body["content"]) // 400))})
        elif self.path.startswith("/slots/0"):
            s.slot_calls.append((self.path.split("action=")[1], body.get("filename")))
            if not s.slot_ok:
                self._send({"error": "slots disabled"}, 501)
            else:
                self._send({"id_slot": 0, "filename": body.get("filename"), "n_restored": 100})
        elif self.path == "/v1/chat/completions":
            s.requests.append(body)
            time.sleep(s.delay)
            msgs = body["messages"]
            text = self.reply(body, msgs)
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                words = text.split(" ")
                for w in words:
                    self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {"content": w + " "}}]}) + "\n\n").encode())
                    self.wfile.flush()
                    time.sleep(0.002)
                self.wfile.write(("data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": sum(len(m["content"] or "") for m in msgs) // 4, "completion_tokens": len(words)},
                                                          "timings": {"predicted_per_second": 33.0, "prompt_per_second": 400.0}}) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self._send(self.json_reply(body, msgs))
        else:
            self._send({}, 404)

    def reply(self, body, msgs):
        last = msgs[-1]["content"] or ""
        if "Vault" in last and "access code" in last:
            if not self.server.answer_needles:
                return "I do not know"
            import re
            return "\n".join(re.findall(r"Vault \d+ access code: ([A-Z]{3}-\d{4})", last)
                             and [f"Vault {v}: {c}" for v, c in re.findall(r"Vault (\d+) access code: ([A-Z]{3}-\d{4})", last)])
        if "codename" in last and "ticket blocks" in last:
            hist = " ".join(m["content"] or "" for m in msgs)       # the server only knows what the client resent
            return ("Harbor Owl, QA-1042" if "Harbor Owl" in hist and "QA-1042" in hist else "no idea")
        if body.get("ignore_eos"):
            return "ok " * int(body["max_tokens"])          # a real server keeps generating to max_tokens
        return "ok " * 40

    def json_reply(self, body, msgs):
        mode = self.server.tool_mode
        if any(m["role"] == "tool" for m in msgs):
            return {"choices": [{"message": {"content": "The ticket is blocked, owned by the integration lead."}}]}
        if mode == "ok":
            tc = [{"id": "c1", "type": "function", "function": {"name": "qa_ticket_status", "arguments": json.dumps({"ticket_id": "QA-1042"})}}]
        elif mode == "badjson":
            tc = [{"id": "c1", "type": "function", "function": {"name": "qa_ticket_status", "arguments": "{ticket_id: "}}]
        elif mode == "badtype":
            tc = [{"id": "c1", "type": "function", "function": {"name": "qa_sum_estimates", "arguments": json.dumps({"hours": "3"})}}]
        else:
            return {"choices": [{"message": {"content": "I will not call a tool."}}]}
        return {"choices": [{"message": {"content": None, "tool_calls": tc}}]}


class TestChat(unittest.TestCase):
    def test_history_kept_and_recorded(self):
        srv = Fake()
        c = lt.Live(srv.base)
        r = lt.check_chat(c, 30, lt.THRESHOLDS["27b"])
        self.assertEqual(len(r["turns"]), 8)
        reqs = [q for q in srv.requests if q.get("stream")]
        self.assertEqual([len(q["messages"]) for q in reqs], [1, 3, 5, 7, 9, 11, 13, 15])    # full history resent each turn
        self.assertTrue(r["history_recall"])
        self.assertTrue(all(t["ttft_s"] is not None and t["tg"] for t in r["turns"]))
        self.assertIsNotNone(r["ttft_warm_median"])
        srv.shutdown()

    def test_recall_fails_without_history(self):
        srv = Fake()
        c = lt.Live(srv.base)
        orig = lt.CHAT_TURNS[:]
        try:
            lt.CHAT_TURNS[:] = ["hello", "Without me repeating it: what is the project's codename and which ticket blocks M2?"]
            self.assertFalse(lt.check_chat(c, 30, {})["history_recall"])
        finally:
            lt.CHAT_TURNS[:] = orig
        srv.shutdown()


class TestTools(unittest.TestCase):
    def run_mode(self, mode):
        srv = Fake(tool_mode=mode)
        r = lt.check_tools(lt.Live(srv.base), 30)
        srv.shutdown()
        return r

    def test_ok_with_followup_tool_message(self):
        srv = Fake()
        r = lt.check_tools(lt.Live(srv.base), 30)
        self.assertTrue(r["call_ok"] and r["followup_ok"])
        self.assertEqual(r["arguments"], {"ticket_id": "QA-1042"})
        # second request carries the assistant tool_calls turn and the tool result
        second = srv.requests[1]["messages"]
        self.assertEqual([m["role"] for m in second], ["user", "assistant", "tool"])
        self.assertEqual(json.loads(second[2]["content"])["status"], "blocked")
        srv.shutdown()

    def test_bad_json_bad_type_no_call(self):
        for mode, frag in (("badjson", "valid JSON"), ("badtype", "wrong type"), ("none", "no tool_calls")):
            r = self.run_mode(mode)
            self.assertFalse(r["call_ok"], mode)
            self.assertIn(frag, r["detail"])
            self.assertFalse(r["followup_ok"])

    def test_parse_unknown_function_and_missing_arg(self):
        ok, why, _ = lt.parse_tool_call({"tool_calls": [{"function": {"name": "nope", "arguments": "{}"}}]}, lt.TOOLS)
        self.assertFalse(ok)
        ok, why, _ = lt.parse_tool_call({"tool_calls": [{"function": {"name": "qa_ticket_status", "arguments": "{}"}}]}, lt.TOOLS)
        self.assertIn("missing required", why)


class TestNeedles(unittest.TestCase):
    def test_prompt_and_recall(self):
        srv = Fake(n_ctx=100000)
        c = lt.Live(srv.base)
        prompt, exp, got = lt.fit_prompt(c, 3000, 3)
        self.assertEqual(sorted(exp), ["11", "23", "58"])
        self.assertLess(abs(got - 3000) / 3000, 0.02)
        self.assertEqual(lt.needle_recall("\n".join(f"Vault {v}: {k}" for v, k in exp.items()), exp), (1.0, []))
        rec, missed = lt.needle_recall("Vault 11: " + exp["11"] + "X", exp)       # longer token must not count
        self.assertEqual(rec, 0.0)
        self.assertEqual(len(missed), 3)
        srv.shutdown()

    def test_slot_restore_then_question_when_file_exists(self):
        srv = Fake(n_ctx=100000)
        c = lt.Live(srv.base)
        with tempfile.TemporaryDirectory() as d:
            prompt, exp, _ = lt.fit_prompt(c, 3000, 3)
            open(os.path.join(d, lt.slot_name("Fake.gguf", 3000, 3, prompt)), "w").close()
            r = lt.check_needles(c, 3000, 3, 60, "Fake.gguf", 400.0, d, log=lambda *_: None)
        self.assertEqual(r["mode"], "restored")
        self.assertEqual([a for a, _ in srv.slot_calls], ["restore"])      # no save when restored
        self.assertEqual(r["recall"], 1.0)
        self.assertIn("restore", r["estimate"])
        srv.shutdown()

    def test_prefill_then_save_when_restore_unavailable(self):
        srv = Fake(n_ctx=100000, slot_ok=False)
        r = lt.check_needles(lt.Live(srv.base), 3000, 1, 60, "Fake.gguf", 400.0, None, log=lambda *_: None)
        self.assertEqual(r["mode"], "prefill")
        self.assertIn("restore_error", r)
        self.assertIn("save_error", r)
        self.assertIn("full prefill", r["estimate"])
        self.assertEqual(r["recall"], 1.0)
        srv.shutdown()

    def test_prebuild_saves_and_skips_restore(self):
        srv = Fake(n_ctx=100000)
        r = lt.check_needles(lt.Live(srv.base), 3000, 3, 60, "Fake.gguf", None, None, log=lambda *_: None, prebuild=True)
        self.assertEqual([a for a, _ in srv.slot_calls], ["save"])
        self.assertTrue(r["saved"])
        srv.shutdown()

    def test_skip_when_n_ctx_too_small(self):
        srv = Fake(n_ctx=4096)
        r = lt.check_needles(lt.Live(srv.base), 131072, 3, 60, "t", None, None, log=lambda *_: None)
        self.assertEqual(r["skipped"], "skipped (n_ctx 4096)")
        srv.shutdown()

    def test_estimate_text_is_honest(self):
        self.assertIn("6900", lt.needle_estimate(131072, False, None))
        self.assertIn("min", lt.needle_estimate(131072, False, 400.0))

    def test_timeout_enforced(self):
        srv = Fake(n_ctx=100000, delay=2.0)
        t0 = time.time()
        with self.assertRaises(Exception):
            lt.check_needles(lt.Live(srv.base), 3000, 1, 1.0, "t", None, None, log=lambda *_: None)
        self.assertLess(time.time() - t0, 30)      # the 2 s server delay exceeds the 1 s deadline -> socket timeout
        srv.shutdown()


def DL(tg, tokens=192):
    return {"tg_server": tg, "completion_tokens": tokens, "valid": tokens >= lt.MIN_DECODE_TOKENS}


class TestTableAndRun(unittest.TestCase):
    def res(self, **ov):
        base = {"model": "27b", "checks": {
            "chat": {"ttft_warm_median": 1.2, "history_recall": True},
            "speed": {"tg_4k": 21.6, "tg_short": 23.0},
            "tools": {"call_ok": True, "followup_ok": True},
            "needles": {"needles": 3, "recall": 1.0, "decode_long": DL(16.0)}},
            "mem": [{"check": "chat", "min_gb": 30.0}], "crashes": 0,
            "vram_peak_gib": {"0000:03:00.0": 14.5, "0000:04:00.0": 15.0}, "card_gib": 16.0}
        base.update(ov)
        return base

    def status(self, rows, name):
        return next(r["status"] for r in rows if r["name"].startswith(name))

    def test_27b_pass(self):
        rows = lt.threshold_table("27b", self.res(), 131072)
        self.assertEqual([r["name"] for r in rows if r["status"] == "FAIL"], [])
        self.assertEqual(self.status(rows, "needles 3/3"), "PASS")
        self.assertEqual(self.status(rows, "decode @128K"), "PASS")

    def test_27b_fail_cases(self):
        r = self.res()
        r["checks"]["speed"]["tg_4k"] = 19.9
        r["checks"]["needles"]["recall"] = 2 / 3
        r["checks"]["needles"]["decode_long"] = DL(14.0)
        r["checks"]["chat"]["ttft_warm_median"] = 2.5
        r["mem"] = [{"check": "x", "min_gb": 17.0}]
        r["crashes"] = 1
        rows = lt.threshold_table("27b", r, 131072)
        for n in ("decode @4K", "needles 3/3", "decode @128K", "warm TTFT", "crashes", "MemAvailable"):
            self.assertEqual(self.status(rows, n), "FAIL", n)

    def test_flashnext_floor_is_warn(self):
        r = self.res(model="flashnext")
        r["checks"]["speed"]["tg_4k"] = 12.0
        r["checks"]["needles"] = {"needles": 3, "recall": 1.0, "decode_long": DL(10.5)}
        rows = lt.threshold_table("flashnext", r, 131072)
        self.assertEqual(self.status(rows, "decode @4K"), "WARN")
        self.assertEqual(self.status(rows, "decode @128K"), "PASS")
        self.assertFalse(any(x["name"].startswith("warm TTFT") for x in rows))      # no TTFT threshold for Flash-Next

    def test_32k_check_is_info_not_threshold(self):
        r = self.res()
        r["checks"]["needles"] = {"needles": 1, "recall": 1.0, "decode_long": DL(5.0)}
        rows = lt.threshold_table("27b", r, 32768)
        self.assertEqual(self.status(rows, "decode @32K"), "INFO")

    def test_short_decode_is_info_invalid(self):
        r = self.res()
        r["checks"]["needles"]["decode_long"] = DL(25.3, tokens=13)          # the 0510 dry-run artefact
        rows = lt.threshold_table("27b", r, 131072)
        row = next(x for x in rows if x["name"].startswith("decode @128K"))
        self.assertEqual(row["status"], "INFO")
        self.assertIn("INFO-invalid", row["name"])

    def test_vram_headroom_gate(self):
        rows = lt.threshold_table("27b", self.res(), 131072)
        self.assertEqual(self.status(rows, "VRAM headroom"), "PASS")          # min 1.0 GiB
        r = self.res(vram_peak_gib={"a": 15.7, "b": 12.0})
        self.assertEqual(self.status(lt.threshold_table("27b", r, 131072), "VRAM headroom"), "FAIL")   # 0.3 < 0.4
        r = self.res(vram_peak_gib={})
        self.assertEqual(self.status(lt.threshold_table("27b", r, 131072), "VRAM headroom"), "SKIP")
        self.assertIsNone(lt.vram_headroom(None, 16.0))

    def test_long_decode_uses_128_plus_tokens(self):
        srv = Fake(n_ctx=100000)
        r = lt.check_needles(lt.Live(srv.base), 3000, 1, 60, "Fake.gguf", None, None, log=lambda *_: None)
        self.assertGreaterEqual(r["decode_long"]["completion_tokens"], 128)
        self.assertTrue(r["decode_long"]["valid"])
        last = srv.requests[-1]
        self.assertTrue(last["ignore_eos"])
        self.assertGreaterEqual(last["max_tokens"], 128)
        srv.shutdown()

    def test_vram_sampled_per_check(self):
        srv = Fake(n_ctx=100000)
        vals = iter([{"d0": 10.0, "d1": 11.0}, {"d0": 15.9, "d1": 11.0}] + [{"d0": 12.0, "d1": 11.0}] * 10)
        res = lt.run_checks(lt.Live(srv.base), "27b", 3000, 1, 60, None, None, log=lambda *_: None, req_timeout=30,
                            vram_fn=lambda: next(vals), card_gib=16.0)
        self.assertEqual(res["vram_peak_gib"], {"d0": 15.9, "d1": 11.0})
        self.assertEqual(next(r["status"] for r in res["table"] if r["name"].startswith("VRAM")), "FAIL")
        srv.shutdown()

    def test_full_run_writes_records_and_survives_timeout(self):
        srv = Fake(n_ctx=100000)
        c = lt.Live(srv.base)
        with tempfile.TemporaryDirectory() as d:
            res = lt.run_checks(c, "27b", 3000, 1, 60, None, None, log=lambda *_: None, req_timeout=30)
            path = lt.write_record(res, d)
            self.assertTrue(os.path.exists(os.path.join(path, "result.json")))
            md = open(os.path.join(path, "record.md")).read()
        self.assertIn("MemAvailable", md)
        self.assertEqual(set(res["checks"]), {"chat", "speed", "tools", "needles"})
        self.assertEqual(len(res["mem"]), 4)
        self.assertEqual(res["crashes"], 0)
        srv.shutdown()
        srv.server_close()      # refuse connections (shutdown alone leaves the socket listening)
        # a dead server: every check errors, crashes counted, record still produced
        res = lt.run_checks(lt.Live(srv.base), "27b", 3000, 1, 5, None, None, log=lambda *_: None, req_timeout=3)
        self.assertEqual(res["overall"], "FAIL")
        self.assertGreaterEqual(res["crashes"], 1)

    def test_cli_main_exit_codes(self):
        srv = Fake(n_ctx=100000)
        with tempfile.TemporaryDirectory() as d:
            rc = lt.main(["run", "--model", "flashnext", "--base", srv.base, "--needle-ctx", "3000", "--needles", "1",
                          "--out", d, "--health-wait", "10", "--only", "tools"])
        self.assertIn(rc, (0, 2))
        srv.shutdown()


class TestVramAndWarmup(unittest.TestCase):
    def test_fdinfo_parse(self):
        import subprocess as sp
        from unittest import mock
        out = "drm-pdev:\t0000:03:00.0\ndrm-resident-vram0:\t8388608 KiB\ndrm-pdev:\t0000:03:00.0\ndrm-resident-vram0:\t1048576 KiB\n" \
              "drm-pdev:\t0000:04:00.0\ndrm-resident-vram0:\t4194304 KiB\n"
        with mock.patch.object(lt.subprocess, "run", return_value=sp.CompletedProcess([], 0, out, "")):
            self.assertEqual(lt.vram_resident_gib("ae-demo"), {"0000:03:00.0": 8.0, "0000:04:00.0": 4.0})
        with mock.patch.object(lt.subprocess, "run", side_effect=sp.TimeoutExpired("x", 1)):
            self.assertIsNone(lt.vram_resident_gib("ae-demo"))
        self.assertAlmostEqual(lt.vram_headroom({"a": 8.0, "b": 15.5}, 16.0), 0.5)

    def test_warmup_cmds_and_flashnext_cap(self):
        pre, resi = ll.warmup_cmds()
        self.assertEqual(pre[1], "prewarm")
        self.assertEqual(pre[pre.index("--n-cpu-moe") + 1], "42")
        self.assertEqual(pre[pre.index("--threads") + 1], ll.PREWARM_THREADS)   # council r1 item 3 (8; 1 = old reader)
        self.assertIn("--rank", pre)
        self.assertEqual(resi[1], "residency")
        self.assertNotIn("--rank", resi)
        argv = ll.build_argv("flashnext", "ae-demo", 18300, 135168, None, ll.DEFAULT_MEMORY_GB["flashnext"], None)
        self.assertIn("--memory=50g", argv)
        self.assertIn("--memory-swap=50g", argv)

    def test_run_warmup_records_outputs(self):
        import subprocess as sp
        from unittest import mock
        with mock.patch.object(lt.subprocess, "run", return_value=sp.CompletedProcess([], 0, "resident 97%", "")) as m:
            w = lt.run_warmup()
        self.assertEqual(m.call_count, 2)
        self.assertEqual(w["residency"]["out"], "resident 97%")
        self.assertIn("prewarm", w["prewarm_cmd"])


class TestLaunch(unittest.TestCase):
    def test_argv_27b(self):
        a = ll.build_argv("27b", "ae-demo", 18300, 135168, "/tmp/slots", None, None)
        s = " ".join(a)
        for frag in ("--name ae-demo", "127.0.0.1:18300:8080", "-sm tensor", "--spec-type draft-mtp", "--spec-draft-n-max 2",
                     "-c 135168", "--slot-save-path /slots", "/tmp/slots:/slots", "-d"):
            self.assertIn(frag, s)
        self.assertNotIn("--memory", s)

    def test_argv_flashnext_memory_and_image(self):
        s = " ".join(ll.build_argv("flashnext", "ae-demo", 18300, 135168, None, 40, "autoengine-llama:newtag"))
        for frag in ("--memory=40g", "--memory-swap=40g", "--n-cpu-moe 42", "-ts 26,22", "autoengine-llama:newtag", "--no-warmup"):
            self.assertIn(frag, s)
        self.assertNotIn("--slot-save-path", s)

    def test_extra_flags_and_ctx_from_fit_probe(self):
        s = " ".join(ll.build_argv("27b", "ae-demo", 18300, 98304, None, None, None, extra=["--no-kv-offload", "-ctk q8_0"]))
        self.assertIn("-c 98304", s)
        self.assertIn("--no-kv-offload", s)
        self.assertIn("-ctk q8_0", s)

    def test_refuses_production_names_and_ports(self):
        with self.assertRaises(SystemExit):
            ll.build_argv("27b", "noevia-inference-llama-1", 18300, 32768, None, None, None)
        for port in (18000, 18295):
            with self.assertRaises(SystemExit):
                ll.build_argv("27b", "ae-demo", port, 32768, None, None, None)


class TestPrebuildGate(unittest.TestCase):
    def test_refuses_before_10z(self):
        self.assertFalse(lt.prebuild_allowed(time.strptime("2026-11-14 09:59", "%Y-%m-%d %H:%M")))
        self.assertTrue(lt.prebuild_allowed(time.strptime("2026-11-14 10:00", "%Y-%m-%d %H:%M")))

    def test_main_refuses_without_touching_the_server(self):
        real = lt.prebuild_allowed
        lt.prebuild_allowed = lambda t: False
        try:
            self.assertEqual(lt.main(["prebuild", "--model", "27b", "--base", "http://127.0.0.1:1"]), 3)
        finally:
            lt.prebuild_allowed = real

    def test_needle_timeout_default_600(self):
        import argparse
        src = open(lt.__file__).read()
        self.assertIn('"--needle-timeout", type=float, default=600', src)
        self.assertNotIn("3600", src)


if __name__ == "__main__":
    unittest.main()
