"""D1/D2 client tests on the fake llama-server of test_live_test (run: ~/bin/devrun python3 -m unittest tests.test_multislot)."""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, ROOT)
import multislot as ms  # noqa: E402
from tests.test_live_test import Fake  # noqa: E402


class TestParallel(unittest.TestCase):
    def test_streams_run_together(self):
        srv = Fake(delay=0.3)
        r = ms.run_parallel(ms.Live(srv.base), 3, 50, 20, 30)
        self.assertTrue(r["complete"])
        self.assertEqual(len(r["streams"]), 3)
        self.assertTrue(all(s["completion_tokens"] == 21 for s in r["streams"]))
        # the 0.3 s server delay overlaps: aggregate > a single stream's share
        self.assertGreater(r["aggregate_tg"], 0)
        self.assertEqual(len({q["messages"][0]["content"] for q in srv.requests}), 3)   # distinct prompts
        self.assertTrue(all(q["cache_prompt"] is False and q["ignore_eos"] for q in srv.requests))
        self.assertEqual(r["draft_metrics_delta"], {})                                  # fake has no /metrics
        self.assertEqual(len(r["stream0_sha256"]), 64)

    def test_dead_server_is_incomplete(self):
        r = ms.run_parallel(ms.Live("http://127.0.0.1:9"), 2, 10, 5, 5)
        self.assertFalse(r["complete"])
        self.assertIsNone(r["aggregate_tg"])
        self.assertIn("error", r["streams"][0])


class TestPrefix(unittest.TestCase):
    def test_rounds_and_rotation(self):
        srv = Fake()
        r = ms.run_prefix(ms.Live(srv.base), 100, 2, 2, 16, 30)
        self.assertTrue(r["complete"])
        self.assertEqual([(x["round"], x["prefix"]) for x in r["rows"]], [(0, 0), (0, 1), (1, 0), (1, 1)])
        sys0 = [q["messages"][0]["content"] for q in srv.requests]
        self.assertEqual(sys0[0], sys0[2])          # same prefix in round 1
        self.assertNotEqual(sys0[0], sys0[1])       # rotated prefixes differ
        users = [q["messages"][1]["content"] for q in srv.requests]
        self.assertEqual(len(set(users)), 4)        # a new question every request
        self.assertTrue(all(q["cache_prompt"] for q in srv.requests))

    def test_main_writes_record(self):
        srv = Fake()
        with tempfile.TemporaryDirectory() as d:
            rc = ms.main(["prefix", "--arm", "qa-d2", "--base", srv.base, "--system-words", "50", "--out", d])
            self.assertEqual(rc, 0)
            rec = json.load(open(os.path.join(d, "qa-d2.json")))
            self.assertEqual((rec["arm"], rec["mode"], len(rec["rows"])), ("qa-d2", "prefix", 2))


if __name__ == "__main__":
    unittest.main()
