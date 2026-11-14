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

    def test_planned_host_cache_flags(self):
        """council r4 item 4: cache_ram_mib / ctx_checkpoints become --cache-ram / --ctx-checkpoints before extra_args;
        an explicit flag in extra_args (the SSD tier's --cache-ram 0) wins; absent fields add nothing. Same in Python."""
        rules = json.load(open(os.path.join(ROOT, "rules.json")))
        base = {"engine": "llamacpp", "image": "prod", "gguf": "qa/qa-model.gguf", "devices": [0], "split_mode": "none",
                "tensor_split": None, "n_cpu_moe": 0, "ctx": 4096, "ubatch": 1024, "batch": 2048, "fa": True,
                "kv_type": "f16", "kv_offload": True, "spec": None, "threads": None, "no_warmup": False,
                "mem_limit_gb": None, "env": {"AE_LOAD_HYGIENE": "1"}}
        cases = [({}, None),
                 ({"cache_ram_mib": 12288, "ctx_checkpoints": 4}, "-c 4096 -np 1 --jinja --metrics --no-webui --host 0.0.0.0 "
                  "--port 8080 --cache-ram 12288 --ctx-checkpoints 4 --alias qa-alias"),
                 ({"cache_ram_mib": 2048, "ctx_checkpoints": 6, "extra_args": ["--cache-ram", "0"]},
                  "--ctx-checkpoints 6 --cache-ram 0 --alias"),
                 ({"cache_ram_mib": None, "ctx_checkpoints": 6, "extra_args": ["-ctxcp", "2"]}, "--port 8080 -ctxcp 2 --alias")]
        for extra, want in cases:
            cfg = dict(base, **extra)
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                json.dump({"config": cfg, "images": rules["images"], "alias": "qa-alias"}, f)
            py = " ".join(server_argv(cfg, rules["images"], "ae-x", 18299, "qa-alias"))
            rs = subprocess.run([BIN, f.name, "--port", "18299", "--name", "ae-x", "--print"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
            os.unlink(f.name)
            self.assertEqual(rs, py, extra)
            if want is None:
                self.assertNotIn("--cache-ram", py)
                self.assertNotIn("--ctx-checkpoints", py)
            else:
                self.assertIn(want, py)
                self.assertEqual(py.count("--cache-ram") + py.count("-cram "), 1 if "cache" in want else 0)


if __name__ == "__main__":
    unittest.main()
