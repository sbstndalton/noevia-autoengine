"""The Rust ae-launch must build byte-identical docker argv to ae/launch.py for every config we have produced."""
import glob, json, os, subprocess, sys, tempfile, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ae.launch import server_argv   # noqa: E402
from ae.rustbin import find as find_bin   # noqa: E402
BIN = find_bin("ae-launch")


@unittest.skipUnless(os.path.exists(BIN), "rust ae-launch not built")
class TestRustLaunch(unittest.TestCase):
    def test_same_argv(self):
        rules = json.load(open(os.path.join(ROOT, "rules.json")))
        n = 0
        for p in glob.glob(os.path.join(ROOT, "state", "iterations", "*", "plan.json")) + \
                glob.glob(os.path.join(ROOT, "state", "plans", "*.json")):
            doc = json.load(open(p))
            images = dict(rules["images"]); images.update(doc.get("engines") or {})
            cfgs = [m["config"] for m in doc.get("models", [])] + doc.get("candidates", [])
            for cfg in cfgs:
                if cfg.get("engine") != "llamacpp":
                    continue
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                    json.dump({"config": cfg, "images": images, "alias": "qa-alias"}, f)
                py = " ".join(server_argv(cfg, images, "ae-x", 18299, "qa-alias"))
                rs = subprocess.run([BIN, f.name, "--port", "18299", "--name", "ae-x", "--print"],
                                    capture_output=True, text=True, timeout=10).stdout.strip()
                os.unlink(f.name)
                self.assertEqual(rs, py, p)
                n += 1
        self.assertGreater(n, 10)

    def test_same_argv_fit_off_cases(self):
        """-fit off edges (council r3 item 2): pinned, tensor split, one card, auto ctx, -fit already in extra_args."""
        rules = json.load(open(os.path.join(ROOT, "rules.json")))
        base = {"engine": "llamacpp", "image": "prod", "gguf": "models/x.gguf", "devices": [0, 1],
                "split_mode": "layer", "tensor_split": [26, 22], "n_cpu_moe": 42, "ctx": 65536, "ubatch": 1024,
                "batch": 1024}
        cases = [{}, {"tensor_split": None}, {"tensor_split": None, "n_cpu_moe": 0, "override_tensor": ["exps=CPU"]},
                 {"devices": [0], "tensor_split": None}, {"split_mode": "tensor"}, {"tensor_split": None, "n_cpu_moe": 0},
                 {"devices": [0], "tensor_split": [1], "n_cpu_moe": 0}, {"ctx": 0},
                 {"extra_args": ["--fit", "off", "--defer-experts"]}, {"override_tensor": []}]
        fits = []
        for kw in cases:
            cfg = dict(base, **kw)
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                json.dump({"config": cfg, "images": rules["images"]}, f)
            py = " ".join(server_argv(cfg, rules["images"], "ae-x", 18299))
            rs = subprocess.run([BIN, f.name, "--port", "18299", "--name", "ae-x", "--print"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
            os.unlink(f.name)
            self.assertEqual(rs, py, kw)
            fits.append("-fit" in py.split())
        self.assertEqual(fits, [True, True, True, True, False, False, False, False, False, True])


if __name__ == "__main__":
    unittest.main()
