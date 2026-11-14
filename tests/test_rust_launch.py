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


    def test_draft_ubatch_same_argv(self):
        """council r5 item 3: draft_ubatch only with a separate draft file; Rust and Python agree on every shape."""
        rules = json.load(open(os.path.join(ROOT, "rules.json")))
        base = {"engine": "llamacpp", "image": next(iter(rules["images"])), "gguf": "models/x.gguf", "devices": [0, 1],
                "split_mode": "layer", "tensor_split": [26, 22], "n_cpu_moe": 0, "ctx": 135168, "ubatch": 1024,
                "batch": 2048, "fa": True, "kv_type": "f16", "kv_offload": True, "env": {}}
        head = {"type": "draft-mtp", "n_max": 2, "model": "m/mtp.gguf"}
        seen = {}
        for name, extra in (("absent", {"spec": head}), ("set", {"spec": head, "draft_ubatch": 256}),
                            ("attached", {"spec": {"type": "draft-mtp", "n_max": 2}, "draft_ubatch": 256}),
                            ("no-spec", {"spec": None, "draft_ubatch": 256})):
            cfg = dict(base, **extra)
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                json.dump({"config": cfg, "images": rules["images"], "alias": "qa-alias"}, f)
            py = " ".join(server_argv(cfg, rules["images"], "ae-x", 18299, "qa-alias"))
            rs = subprocess.run([BIN, f.name, "--port", "18299", "--name", "ae-x", "--print"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
            os.unlink(f.name)
            self.assertEqual(rs, py, name)
            seen[name] = py
        self.assertIn("--spec-draft-ngl 99 --spec-draft-n-ubatch 256 --spec-draft-n-max 2", seen["set"])
        for name in ("absent", "attached", "no-spec"):
            self.assertNotIn("--spec-draft-n-ubatch", seen[name], name)


if __name__ == "__main__":
    unittest.main()
