"""demo_quality comparison tests, no GPU (run: ~/bin/devrun python3 -m unittest tests.test_demo_quality)."""
import math
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, ROOT)
import demo_quality as dq  # noqa: E402
import json


def json_copy(x):
    return json.loads(json.dumps(x))


def step(tok, top):
    return {"tok": tok, "top": {k: math.log(v) for k, v in top.items()}}


def arm(steps, acc=(50, 100), smoke=9, answers=None, repeats=None):
    return {"g2_steps": steps, "g2_tokens": [[s["tok"] for s in p] for p in steps],
            "g2_timings": [{"draft_n": acc[1], "draft_n_accepted": acc[0]}],
            "smoke": {"score": smoke, "answers": answers or ["a"]}, "repeats": repeats or []}


SAME = [[step("1", {"1": 0.9, "2": 0.05}), step("3", {"3": 0.7, "4": 0.2})]] * 2


class TestCompare(unittest.TestCase):
    def test_identity_pass(self):
        r = dq.compare_arms(arm(SAME), arm(SAME), "identity")
        self.assertTrue(r["pass"], r["checks"])
        self.assertEqual(r["g2"]["identical_prompts"], 2)
        self.assertEqual(r["g2"]["max_dlogprob"], 0.0)

    def test_identity_fails_on_logprob_drift(self):
        cand = [[step("1", {"1": 0.9, "2": 0.05}), step("3", {"3": 0.69, "4": 0.2})]] * 2
        r = dq.compare_arms(arm(SAME), arm(cand), "identity")
        self.assertFalse(r["checks"]["logprob_within_1e-3"])
        self.assertTrue(r["checks"]["tokens_identical"])

    def test_identity_fails_on_acceptance_change(self):
        r = dq.compare_arms(arm(SAME), arm(SAME, acc=(51, 100)), "identity")
        self.assertFalse(r["checks"]["acceptance_same"])

    def test_near_tie_divergence_passes_iq4nl(self):
        ref = [[step("1", {"1": 0.9, "2": 0.05}), step("3", {"3": 0.46, "4": 0.44})]]
        cand = [[step("1", {"1": 0.9, "2": 0.05}), step("4", {"3": 0.44, "4": 0.46})]]
        g = dq.compare_steps(ref, cand)
        self.assertEqual(len(g["divergences"]), 1)
        d = g["divergences"][0]
        self.assertEqual((d["pos"], d["cand_rank_in_ref"]), (1, 1))
        self.assertTrue(d["near_tie"])
        self.assertLess(d["ref_gap"], dq.NEAR_TIE)
        self.assertEqual(g["clear_winner_divergences"], [])

    def test_clear_winner_divergence_is_bug(self):
        ref = [[step("1", {"1": 0.9, "2": 0.05})] * 100]
        cand = [[step("1", {"1": 0.9, "2": 0.05})] * 50 + [step("2", {"1": 0.4, "2": 0.5})] * 50]
        r = dq.compare_arms(arm(ref), arm(cand), "iq4nl")
        self.assertFalse(r["checks"]["divergences_near_tie"])
        self.assertFalse(r["pass"])
        self.assertEqual(r["g2"]["positions"], 51)       # stops at the first divergence

    def test_iq4nl_thresholds(self):
        r = dq.compare_arms(arm(SAME), arm(SAME, acc=(51, 100)), "iq4nl")
        self.assertTrue(r["pass"], r["checks"])           # +2 % acceptance is within 3 %
        r = dq.compare_arms(arm(SAME), arm(SAME, acc=(52, 100)), "iq4nl")
        self.assertFalse(r["checks"]["acceptance"])       # +4 % is not
        r = dq.compare_arms(arm(SAME), arm(SAME, smoke=8), "iq4nl")
        self.assertFalse(r["checks"]["smoke"])            # step 3 needs the same smoke

    def test_ncm34_acceptance_tolerance(self):
        r = dq.compare_arms(arm(SAME), arm(SAME, acc=(52, 100), smoke=8), "ncm34")
        self.assertTrue(r["checks"]["acceptance"])        # +4 % within 5 %
        self.assertFalse(r["checks"]["smoke"])            # smoke loss fails step 5

    def test_identity_without_draft_head(self):
        no = arm(SAME)
        no["g2_timings"] = [{"draft_n": 0, "draft_n_accepted": 0}]
        r = dq.compare_arms(no, json_copy(no), "identity")
        self.assertTrue(r["pass"], r["checks"])

    def test_job2_arms_build(self):
        cfg = dq.arm_cfg(dq.ARMS["27b-nl512-nomtp"])
        self.assertIsNone(cfg["spec"])
        self.assertEqual(cfg["env"]["GGML_SYCL_IQ4NL_NCOLS"], "1")
        self.assertNotIn("GGML_SYCL_B50LINK", cfg["env"])
        self.assertEqual(dq.arm_cfg(dq.ARMS["fn-ncm34"])["tensor_split"], [41, 8])

    def test_repeats_checked(self):
        bad = arm(SAME, repeats=[[["1", "4"]]])
        r = dq.compare_arms(arm(SAME), bad, "identity")
        self.assertFalse(r["checks"]["repeats_identical"])


if __name__ == "__main__":
    unittest.main()
