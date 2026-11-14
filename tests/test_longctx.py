"""Council r5 item 7: the natural-text long-context yardstick (ae/bench.py natural_filler / long_probe, fit128k --long)."""
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from ae import bench  # noqa: E402


def chars4(t):                       # stand-in tokenizer: 1 token per 4 characters
    return len(t) // 4


def words(t):                        # a second one, not proportional to characters
    return len(t.split()) + t.count(".")


class TestFiller(unittest.TestCase):
    def test_frozen_corpus_is_v1(self):
        txt = open(bench.LONG_CORPUS).read()
        self.assertIn("MIT License", txt.split("=== corpus start ===")[0])
        body = bench.long_corpus()
        import hashlib
        sha = txt.split("sha256 of the corpus body: ", 1)[1].split("\n", 1)[0]
        self.assertEqual(hashlib.sha256(body.encode()).hexdigest(), sha)   # the vendored file was not edited
        self.assertGreater(chars4(body), 135_000)                          # enough for the 128K target

    def test_deterministic_and_within_1pct(self):
        for tok in (chars4, words):
            for tgt in (4096, 65536 - 400, 131072 - 400):
                if tok is words and tgt > 60000:
                    continue                                                # ~90K words in the corpus
                a, n = bench.natural_filler(tgt, tok)
                b, m = bench.natural_filler(tgt, tok)
                self.assertEqual(a, b)
                self.assertEqual(n, m)
                self.assertLessEqual(n, tgt)
                self.assertGreaterEqual(n, tgt * 0.99, (tok.__name__, tgt, n))
                self.assertEqual(n, tok(a))
                self.assertEqual(a.count(bench.LONG_NEEDLE), 1)
                self.assertTrue(0.3 < a.index(bench.LONG_NEEDLE) / len(a) < 0.7)

    def test_too_short_corpus_raises(self):
        with self.assertRaises(ValueError):
            bench.natural_filler(10_000, chars4, corpus="word " * 100)


class TestLongProbe(unittest.TestCase):
    def test_three_arms_share_the_prefix(self):
        calls = []

        def req(self, path, body=None, timeout=None):
            if path == "/tokenize":
                return {"tokens": [0] * chars4(body["content"])}
            calls.append(body)
            first = len(calls) % 3 == 1                                    # story, summary, needle per target
            content = "The code is QA-7319-KESTREL." if "Question:" in body["messages"][0]["content"] else "Once upon a time"
            return {"choices": [{"message": {"content": content}}],
                    "timings": {"prompt_n": 70000 if first else 30, "cache_n": 0 if first else 69970,
                                "prompt_per_second": 400.0 if first else 50.0, "predicted_per_second": 12.5,
                                "predicted_n": body["max_tokens"], "draft_n": 100, "draft_n_accepted": 70}}
        with mock.patch.object(bench.Client, "_req", req):
            r = bench.long_probe("http://x", log=lambda *_: None)
        self.assertEqual(r["yardstick"], "ae-speed-v1.1-long")
        self.assertEqual(len(calls), 6)
        self.assertTrue(all(c["cache_prompt"] for c in calls))
        for k in ("64k", "128k"):
            row = r[k]
            self.assertEqual(row["pp"], 400.0)                           # the story request pays the full prefill
            self.assertTrue(row["needle"]["correct"])
            self.assertAlmostEqual(row["summary"]["acceptance"], 0.7)
            self.assertLessEqual(row["filler_tokens"], int(k[:-1]) * 1024 - 400)
        self.assertIn("Write a long, detailed story", calls[0]["messages"][0]["content"])
        self.assertTrue(calls[1]["messages"][0]["content"].endswith("Summary:"))
        self.assertFalse(calls[2]["ignore_eos"])


class TestFit128kArgv(unittest.TestCase):
    def test_long_flag_routes_to_the_long_probe(self):
        import fit128k
        seen = []

        def probe(rules, tag, spec, kv_host=False, long=False):
            seen.append((tag, long))
            return {"ok": True}
        with mock.patch.object(fit128k, "probe", probe), mock.patch.object(fit128k, "memavail_gb", lambda: 50.0), \
                mock.patch.object(fit128k, "OUT", os.path.join(ROOT, "state", "tmp", "fit128k-test")), \
                mock.patch.object(sys, "argv", ["fit128k.py", "--long", "27b"]), \
                mock.patch("builtins.print"):
            fit128k.main()
        self.assertEqual(seen, [("27b", True)])
        p = os.path.join(ROOT, "state", "tmp", "fit128k-test", "result-long.json")
        self.assertTrue(os.path.exists(p))
        os.unlink(p)
        os.rmdir(os.path.dirname(p))


if __name__ == "__main__":
    unittest.main()
