"""tools/detjob.py verdicts (council r4 item 2 + bf16nc ship check): pure functions only, no GPU."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import detjob  # noqa: E402


def steps(seed: int, n: int = 3, lp: float = -0.5):
    return [{"tok": str(seed + i), "top": {str(seed + i): lp, "x": -2.0}} for i in range(n)]


def run(tg=18.0, tg4=18.0, pp=230.0, pp16=200.0, smoke=9, id_lp=-0.5, texts=None, noisy=False, fa=None):
    return {"tg": tg, "tg_4k": tg4, "pp": pp, "pp16k": pp16, "smoke": {"score": smoke},
            "id_steps": [steps(10 * p, lp=id_lp) for p in range(detjob.N_ID)], "g2_texts": texts or ["t1", "t2"],
            "c1": {"noisy": noisy, "cache_unstable": False}, "fa_kernels": fa or []}


class TestDetjob(unittest.TestCase):
    def test_fa_kernel_lines(self):
        log = ("x\n[FA-KERNEL] first use: ONEDNN for prefill (q rows 1024, n_kv 4096, D 256, device 0)\n"
               "[FA-KERNEL] first use: VEC for decode (q rows 1, n_kv 4096, D 256, device 0)\n")
        fa = detjob.fa_kernels(log)
        self.assertEqual(fa, ["ONEDNN for prefill", "VEC for decode"])
        self.assertTrue(detjob.prefill_onednn(fa))
        self.assertFalse(detjob.prefill_onednn(["TILE for prefill", "VEC for decode"]))

    def test_identity_bitwise(self):
        self.assertTrue(detjob.identity(run(), run())["pass"])
        self.assertFalse(detjob.identity(run(), run(id_lp=-0.5000001))["pass"])     # logprobs must be bitwise equal
        self.assertFalse(detjob.identity(run(), run(texts=["t1", "t3"]))["pass"])

    def test_det_verdict_speed_bounds(self):
        a = [run(), run()]
        self.assertTrue(detjob.det_verdict([run(tg=17.9), run(pp=224.0)], a)["pass"])    # -0.6 % decode, -2.6 % pp
        self.assertFalse(detjob.det_verdict([run(tg=17.7), run()], a)["pass"])          # -1.7 % decode
        self.assertFalse(detjob.det_verdict([run(pp16=190.0), run()], a)["pass"])       # -5 % at 16K
        self.assertFalse(detjob.det_verdict([run(), run(noisy=True)], a)["pass"])        # a noisy run voids its round
        self.assertFalse(detjob.det_verdict([run(smoke=7), run()], a)["pass"])
        self.assertFalse(detjob.det_verdict([run(), run(id_lp=-0.4)], a)["pass"])        # not identical across launches

    def test_bf16nc_gain_needs_both_rounds(self):
        thr = {"g2_kl_mean": 0.05, "g2_top1_min": 0.90, "smoke_drop_max": 1}
        z = [run(), run()]
        v = detjob.bf16nc_verdict([run(tg4=18.5), run(tg4=18.2)], z, thr)
        self.assertFalse(v["gain_ok"])                                                  # +2.8 % and +1.1 %
        v = detjob.bf16nc_verdict([run(tg4=18.5), run(tg4=18.5)], z, thr)
        self.assertTrue(v["gain_ok"])


if __name__ == "__main__":
    unittest.main()
