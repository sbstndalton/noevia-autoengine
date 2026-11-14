"""Council r5 item 2: readiness seen within 0.25 s (ae/bench.py Client.wait_healthy, tools/live_run.py wait_healthy)."""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from ae import bench  # noqa: E402

LOG = ("0.00.012.000 I build: 1 (x)\n"
       "0.18.575.001 I srv  server_run_i: model loaded\n"
       "0.18.575.017 I srv  server_on_li: listening on http://0.0.0.0:8080\n")


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


class TestBenchWait(unittest.TestCase):
    def client(self, healthy_after):
        clock = FakeClock()
        c = bench.Client("http://127.0.0.1:1")
        t0 = clock.t

        def req(path, body=None, timeout=None):
            if clock.t - t0 >= healthy_after:
                return {"status": "ok"}
            raise OSError("refused")
        c._req = req
        return c, clock

    def test_healthy_at_1_1_s_is_seen_by_1_35_s(self):
        c, clock = self.client(1.1)
        with mock.patch.object(bench, "time", clock):
            took = c.wait_healthy(60)
        self.assertGreaterEqual(took, 1.1)
        self.assertLessEqual(took, 1.35)

    def test_after_120_s_polls_every_2_s(self):
        c, clock = self.client(130.1)
        with mock.patch.object(bench, "time", clock), contextlib.redirect_stdout(io.StringIO()):
            took = c.wait_healthy(600)
        self.assertGreaterEqual(took, 130.1)
        self.assertLessEqual(took, 132.1)

    def test_timeout_still_raises_and_watchdog_line_prints(self):
        c, clock = self.client(10_000)
        out = io.StringIO()
        with mock.patch.object(bench, "time", clock), contextlib.redirect_stdout(out):
            with self.assertRaises(TimeoutError):
                c.wait_healthy(200)
        self.assertIn("waiting for health:", out.getvalue())          # the evalq idle watchdog line

    def test_exited_server_raises(self):
        c, clock = self.client(10_000)
        with mock.patch.object(bench, "time", clock):
            with self.assertRaises(RuntimeError):
                c.wait_healthy(60, alive=lambda: False)

    def test_ready_log_time(self):
        self.assertEqual(bench.ready_log_s(LOG), 18.575)
        self.assertEqual(bench.ready_log_s("1.02.500.250 I srv  server_run_i: model loaded\n"), 62.5)
        self.assertIsNone(bench.ready_log_s("0.01.000.000 I srv  load_model: loading\n"))
        c, clock = self.client(2.0)
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
            f.write(LOG)
        try:
            with mock.patch.object(bench, "time", clock):
                c.wait_healthy(60, log_path=f.name)
        finally:
            os.unlink(f.name)
        self.assertEqual(c.t_ready_log, 18.575)


class TestLiveRunWait(unittest.TestCase):
    def setUp(self):
        import test_live_run as tl
        self.tl = tl
        self.h = tl.FakeHost("2026-11-14T10:05:00")
        self.r = tl.make_runner(self.h)
        self.h.live_exists = self.h.live_running = True

    def healthy_after(self, s):
        t0 = self.h.t
        orig = self.h.http_get

        def http_get(url, timeout=10):
            if url.endswith(":18300/health"):
                return (200, "{}") if (self.h.t - t0).total_seconds() >= s else (0, "refused")
            return orig(url, timeout)
        self.h.http_get = http_get

    def test_health_every_quarter_second_state_every_5_s(self):
        self.healthy_after(12.1)
        self.h.prod_logs = LOG
        calls = []
        orig = self.r.live_state

        def live_state():
            calls.append(self.h.t)
            return orig()
        self.r.live_state = live_state
        t0 = self.h.t
        self.assertTrue(self.r.wait_healthy(60))
        took = (self.h.t - t0).total_seconds()
        self.assertGreaterEqual(took, 12.1)
        self.assertLessEqual(took, 12.35)
        gaps = [(b - a).total_seconds() for a, b in zip(calls, calls[1:])]
        self.assertTrue(gaps and min(gaps) >= 5.0, gaps)                # live_state at most once per 5 s
        self.assertEqual(len(calls), 3)                                   # t = 0, 5, 10
        self.assertEqual(self.r.health_s, round(took, 2))
        self.assertEqual(self.r.t_ready_log, 18.575)

    def test_timeout_returns_false(self):
        self.healthy_after(10_000)
        self.assertFalse(self.r.wait_healthy(30))

    def test_abort_mid_wait_raises(self):
        self.healthy_after(10_000)
        orig = self.h.sleep

        def sleep(s):
            orig(s)
            if (self.h.t - self.t_start).total_seconds() > 3:
                self.r.abort.set()
                self.r.abort_reason = "test"
        self.t_start = self.h.t
        self.h.sleep = sleep
        with self.assertRaises(self.tl.lr.Aborted):
            self.r.wait_healthy(60)


if __name__ == "__main__":
    unittest.main()
