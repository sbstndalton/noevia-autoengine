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


if __name__ == "__main__":
    unittest.main()
