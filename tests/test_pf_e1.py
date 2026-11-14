import json
import os
import tempfile
import unittest

from tools import pf_e1


def st(toks, lp=-0.1):
    return [{"tok": t, "top": {t: lp}} for t in toks]


class PfE1Test(unittest.TestCase):
    def test_first_diff(self):
        self.assertIsNone(pf_e1.first_diff(st("ab"), st("ab")))
        self.assertEqual(pf_e1.first_diff(st("ab"), st("ab", -0.2)), 0)
        self.assertEqual(pf_e1.first_diff(st("ab"), st("ac")), 1)

    def test_verdict(self):
        with tempfile.TemporaryDirectory() as d:
            same = [st("ab"), st("cd")]
            noisy = [st("ab"), st("cd", -0.3)]
            arms = {"fn-flags": {"g2_steps": same}, "fn-flags2": {"g2_steps": noisy},
                    "fn-rep": {"g2_steps": same, "repeat_steps": same, "smoke": {"score": 8},
                               "g2_timings": [{"prompt_n": 26}, {"prompt_n": 13}], "prefill": [{"prompt_per_second": 50.0}]},
                    "fn-dnn0": {"g2_steps": same, "repeat_steps": same}, "fn-dnn0-2": {"g2_steps": same}}
            for n, a in arms.items():
                with open(os.path.join(d, f"{n}.json"), "w") as f:
                    json.dump(a, f)
            r = pf_e1.report(d)
            self.assertEqual(r["verdict"], "oneDNN CONFIRMED")
            self.assertEqual(r["prompt_n"], [26, 13])
            self.assertEqual(r["pairs"]["on: fn-flags vs fn-flags2 (launches)"]["first_diff"], [None, 0])
            with open(os.path.join(d, "fn-dnn0-2.json"), "w") as f:
                json.dump({"g2_steps": noisy}, f)
            self.assertEqual(pf_e1.report(d)["verdict"], "NOT oneDNN (still noisy with DNN=0)")


if __name__ == "__main__":
    unittest.main()
