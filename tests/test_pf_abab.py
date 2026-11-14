import json
import os
import tempfile
import unittest

from tools import pf_abab


def steps(toks):
    return [[{"tok": t, "top": {t: -0.1, "x": -2.5}} for t in p] for p in toks]


class PfAbabTest(unittest.TestCase):
    def test_step_plan_sets_image_env_and_local_mount(self):
        base = {"step": "040a", "engine": "ae-llama-ssd", "engines": {"ae-llama-ssd": {"ref": "old"}},
                "models": [{"slot": "default", "gguf": "g", "config": {
                    "image": "ae-llama-ssd", "env": {"AE_VERIFY_MAX": "4"},
                    "mounts": ["/home/x/autoengine/state/ssd/Model-1:/ae/ssd:ro", "/other:/o:ro"]}}]}
        p = pf_abab.step_plan(base, "pf1b", "img:1", {"GGML_AE_PREFETCH": "0"}, "off")
        cfg = p["models"][0]["config"]
        self.assertEqual((p["step"], p["engine"], p["engines"]), ("pf1b", "ae-llama-pf", {"ae-llama-pf": {"ref": "img:1", "tool": "/app/llama-server"}}))
        self.assertEqual(cfg["image"], "ae-llama-pf")
        self.assertEqual(cfg["env"], {"AE_VERIFY_MAX": "4", "GGML_AE_PREFETCH": "0"})
        self.assertEqual(cfg["mounts"], [f"{pf_abab.ROOT}/state/ssd/Model-1:/ae/ssd:ro", "/other:/o:ro"])
        self.assertEqual(base["models"][0]["config"]["env"], {"AE_VERIFY_MAX": "4"})   # base not mutated

    def test_sink_stats_parses_teardown_lines(self):
        log = ("[kimi_cpu_sink_cache] reason=periodic hits=1 misses=1\n"
               "[kimi_cpu_sink_prefetch] reason=destroy topk=64 issued=10 hits=4 unused=6 reader_bytes=99 spill_us=1 "
               "width=3 novel_r=5,4,3 novel_routed_r=2,1,0\n"
               "[kimi_cpu_sink_cache] reason=before_destroy hits=300 misses=20 x=1.5\n")
        s = pf_abab.sink_stats(log)
        self.assertEqual((s["issued"], s["hits"], s["novel"], s["novel_routed"]), (10, 4, 12, 3))
        self.assertEqual((s["cache_hits"], s["cache_misses"]), (300, 20))
        self.assertEqual(pf_abab.sink_stats("nothing"), {})

    def test_report_gate(self):
        with tempfile.TemporaryDirectory() as d:
            same, other = steps([["a", "b"], ["c", "d"]]), steps([["a", "b"], ["c", "z"]])
            for tag, g2, smoke in (("A1", same, 8), ("B1", other, 8), ("A2", same, 7), ("B2", same, 8)):
                with open(os.path.join(d, f"M.{tag}.json"), "w") as f:
                    json.dump({"tg": 1.0, "tg_4k": 1.0, "smoke": {"score": smoke}, "g2_steps": g2}, f)
            r = pf_abab.report(d)
            self.assertEqual([x["tag"] for x in r["rows"]], ["A1", "B1", "A2", "B2"])
            self.assertEqual(r["quality"]["A1-A2"]["top1"], 1.0)
            self.assertEqual(r["quality"]["A1-B1"]["top1"], 0.75)
            self.assertFalse(r["gate"]["pass"])       # A-vs-B below the A-vs-A floor
            with open(os.path.join(d, "M.B1.json"), "w") as f:
                json.dump({"smoke": {"score": 6}, "g2_steps": same}, f)
            self.assertFalse(pf_abab.report(d)["gate"]["pass"])   # smoke spread 2
            with open(os.path.join(d, "M.B1.json"), "w") as f:
                json.dump({"smoke": {"score": 8}, "g2_steps": same}, f)
            self.assertTrue(pf_abab.report(d)["gate"]["pass"])


if __name__ == "__main__":
    unittest.main()
