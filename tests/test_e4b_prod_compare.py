"""e4b_prod_compare tests: pure helpers only, no docker, no GPU.
Run: ~/bin/devrun python3 -m unittest tests.test_e4b_prod_compare"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, ROOT)
import e4b_prod_compare as e  # noqa: E402

INI = "version = 1\n\n[*]\nsleep-idle-seconds = 1800\nno-kv-offload = true\nfit = on\n\n[m]\nno-kv-offload = true\nctx-size = 8\n"


class T(unittest.TestCase):
    def test_kvo_drops_only_global(self):
        out = e.drop_kv_offload_off(INI)
        self.assertNotIn("no-kv-offload", out.split("[m]")[0])
        self.assertIn("no-kv-offload = true", out.split("[m]")[1])   # per-model entries stay as production has them
        self.assertEqual(len(out.splitlines()), len(INI.splitlines()) - 1)

    def test_set_model_keys(self):
        out = e.set_model_keys(INI, "m", {"ctx-size": "16", "cache-type-k": "f16"})
        sec = out.split("[m]")[1]
        self.assertIn("ctx-size = 16", sec)
        self.assertIn("cache-type-k = f16", sec)
        self.assertNotIn("ctx-size = 8", out)
        self.assertEqual(out.split("[m]")[0], INI.split("[m]")[0])         # other sections untouched

    def test_argv_never_production(self):
        a = e.docker_argv("img:x", ["--port", "8080"], "/c", "/k")
        self.assertEqual(a[a.index("--name") + 1], "ae-live")
        self.assertIn("127.0.0.1:18300:8080", a)
        dev = a[a.index("--device") + 1]
        self.assertEqual(dev.count(":"), 2)                                  # src:dst:perm, nothing else
        self.assertEqual(dev.split(":")[0], os.path.realpath(e.GPU1))        # GPU1 only
        self.assertNotEqual(dev.split(":")[0], os.path.realpath("/dev/dri/by-path/pci-0000:04:00.0-render"))

    def test_cpu_ref_maps_no_gpu(self):
        a = e.docker_argv("img:x", [], "/c", "/k", gpu=False)
        self.assertNotIn("--device", a)
        self.assertEqual(e.ARMS["C"][2]["device"], "none")

    def test_out_is_absolute(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            cwd = os.getcwd()
            os.chdir(d)
            try:
                seen = {}
                orig = e.report2
                e.report2 = lambda out: seen.setdefault("out", out) or ""
                e.main(["report2", "--out", "rel/x"])
            finally:
                e.report2 = orig
                os.chdir(cwd)
            self.assertTrue(os.path.isabs(seen["out"]))

    def test_verdict_identity(self):
        st = [[{"tok": "a", "top": {"a": -0.1, "b": -2.5}}, {"tok": "b", "top": {"b": -0.2, "c": -2.0}}]]
        arm = {"g2_steps": st, "smoke": {"score": 9}}
        v = e.verdict(arm, arm)
        self.assertTrue(v["pass"])
        self.assertEqual(v["top1"], 1.0)


if __name__ == "__main__":
    unittest.main()
