"""measured_best needs a passing G2 gate (lead 2026-11-14 16:49Z): ae.qgate + learn/promote_pending.
Run: ~/bin/devrun python3 -m unittest tests.test_qgate (no GPU, QA data only)."""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ae import iterate, qgate  # noqa: E402
from ae.store import model_key  # noqa: E402

real_g2_pass = qgate.g2_pass            # before any test patches it

REF = "autoengine-llama:qa-g2"
CFG = {"engine": "llamacpp", "image": "qa", "gguf": "models/qa/QA-Absent-Q4_0.gguf", "devices": [0, 1],
       "split_mode": "layer", "tensor_split": None, "n_cpu_moe": 30, "ctx": 32768, "ubatch": 1024, "batch": 1024,
       "kv_type": "f16", "spec": {"type": "draft-mtp", "n_max": 2}, "env": {"QA_FLAG": "1"}, "extra_args": []}


def demoq(d, rows, arms):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "report.json"), "w") as f:
        json.dump({"rows": rows}, f)
    for name, (cfg, ref) in arms.items():
        with open(os.path.join(d, f"{name}.json"), "w") as f:
            json.dump({"arm": name, "cfg": cfg, "argv": ["docker", "run", "--name", "ae-run", ref, "--port", "1"]}, f)


class TestG2Match(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="qa-demoq-")

    def row(self, **kw):
        return dict({"step": "qa 1", "ref": "qa-off", "cand": "qa-on", "mode": "iq4nl", "pass": True,
                     "top1": 0.999, "kl_mean": 1e-4, "smoke": [9, 9]}, **kw)

    def test_matching_passing_row(self):
        arm_cfg = dict(CFG, image="gate-key", ctx=4096, extra_args=["--cache-ram", "0"])     # ctx/extra/key may differ
        demoq(self.d, [self.row()], {"qa-on": (arm_cfg, REF)})
        q = qgate.g2_pass(CFG, REF, self.d)
        self.assertEqual((q["cand"], q["ref"], q["top1"]), ("qa-on", "qa-off", 0.999))

    def test_no_evidence(self):
        self.assertIsNone(qgate.g2_pass(CFG, REF, self.d))                                     # no report at all
        demoq(self.d, [self.row()], {})
        self.assertIsNone(qgate.g2_pass(CFG, REF, self.d))                                     # arm json missing
        cases = {
            "failed row": ([self.row(**{"pass": False})], CFG, REF),
            "reference-only row": ([self.row(mode="ref", ref=None)], CFG, REF),
            "other image": ([self.row()], CFG, "autoengine-llama:other"),
            "other env": ([self.row()], dict(CFG, env={"QA_FLAG": "0"}), REF),
            "extra env flag": ([self.row()], dict(CFG, env={"QA_FLAG": "1", "B50LINK": "2"}), REF),
            "other spec": ([self.row()], dict(CFG, spec={"type": "draft-mtp", "n_max": 3}), REF),
            "other placement": ([self.row()], dict(CFG, n_cpu_moe=42), REF),
        }
        for name, (rows, arm_cfg, ref) in cases.items():
            demoq(self.d, rows, {"qa-on": (arm_cfg, ref)})
            self.assertIsNone(qgate.g2_pass(CFG, REF, self.d), name)


class TestLearnNeedsG2(unittest.TestCase):
    """A BETTER ABAB without G2 evidence waits in measured_best_pending; promote_pending promotes it after G2."""
    G = CFG["gguf"]

    def setUp(self):
        from tests.test_c1 import TestRunAbab
        self.helper = TestRunAbab("test_better_verdict_supplies_two_confirming_runs_to_measured_best")
        self.helper.setUp()                                 # temp AE root, plans s-a / s-b, G2 patched as passed
        self.addCleanup(self.helper.doCleanups)
        self.d = os.path.join(self.helper.ae, "demoq")
        p = mock.patch.object(qgate, "DEMOQ_DIR", self.d)   # the real gate, on an empty evidence dir
        p.start()
        self.addCleanup(p.stop)

    def rules(self):
        return iterate.Rules.load(os.path.join(self.helper.ae, "rules.json"))

    def test_pending_until_g2_then_promoted(self):
        mk = model_key(self.G)
        with mock.patch.object(qgate, "g2_pass", real_g2_pass):       # undo the helper's "G2 passed" patch
            rep, _ = self.helper.run_it([10.0, 11.0, 10.1, 11.2])
            self.assertEqual(rep["models"][0]["verdict"], "better")
            self.assertEqual(rep["models"][0]["learned"], 0)                    # speed alone: no promotion
            r = self.rules()
            self.assertNotIn(mk, r.measured_best)
            (ent,) = r.data["measured_best_pending"][mk].values()
            self.assertTrue(ent["awaiting_g2"])
            self.assertEqual(ent["promote"]["config"]["n_cpu_moe"], 30)
            self.assertEqual(iterate.promote_pending(r), [])                   # still no evidence
            ref = r.images[ent["promote"]["config"]["image"]]["ref"]
            demoq(self.d, [{"step": "qa", "ref": "qa-a", "cand": "qa-b", "mode": "iq4nl", "pass": True, "top1": 1.0}],
                  {"qa-b": (dict(ent["promote"]["config"], ctx=4096), ref)})
            self.assertEqual(iterate.promote_pending(r), [mk])
            r.save()
            r = self.rules()
            self.assertEqual(r.measured_best[mk]["config"]["n_cpu_moe"], 30)
            self.assertEqual(r.measured_best[mk]["quality_g2"]["cand"], "qa-b")
            self.assertNotIn(mk, r.data.get("measured_best_pending", {}))
            self.assertEqual(iterate.promote_pending(r), [])                   # idempotent


if __name__ == "__main__":
    unittest.main()
