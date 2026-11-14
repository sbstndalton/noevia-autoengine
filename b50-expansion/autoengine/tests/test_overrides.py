import unittest

from ae.cli import parse_sets
from ae.iterate import apply_overrides


class OverrideTest(unittest.TestCase):
    def test_parse_sets_json_and_strings(self):
        self.assertEqual(parse_sets(["n_cpu_moe=34", "tensor_split=[41,8]", "env.AE_X=on", "label=abc"]),
                         {"n_cpu_moe": 34, "tensor_split": [41, 8], "env.AE_X": "on", "label": "abc"})

    def test_parse_sets_rejects_missing_value(self):
        with self.assertRaises(SystemExit):
            parse_sets(["n_cpu_moe"])

    def test_apply_overrides_keys_and_env_copy(self):
        env = {"A": "1"}
        cfg = {"n_cpu_moe": 42, "tensor_split": [26, 22], "env": env}
        out = apply_overrides(cfg, {"n_cpu_moe": 34, "tensor_split": [41, 8], "env.B": 2})
        self.assertEqual(out["n_cpu_moe"], 34)
        self.assertEqual(out["tensor_split"], [41, 8])
        self.assertEqual(out["env"], {"A": "1", "B": "2"})
        self.assertEqual(env, {"A": "1"})           # the caller's env dict is not mutated

    def test_no_overrides_is_identity(self):
        cfg = {"n_cpu_moe": 42}
        self.assertIs(apply_overrides(cfg, None), cfg)
        self.assertEqual(cfg, {"n_cpu_moe": 42})


class BestConfigTest(unittest.TestCase):
    def test_best_config_copies_and_retargets(self):
        from ae.iterate import best_config
        from ae.store import model_key

        class R:
            measured_best = {}
        g = "candidates/x/Model-Q4.gguf"
        base = {"image": "old", "n_cpu_moe": 42, "extra_args": ["--a"], "env": {"K": "1"}}
        R.measured_best[model_key(g)] = {"config": base}
        cfg = best_config(R, g, "ae-llama", ["--b"])
        self.assertEqual(cfg["image"], "ae-llama")
        self.assertEqual(cfg["extra_args"], ["--a", "--b"])
        cfg["env"]["K"] = "2"
        self.assertEqual(base["env"]["K"], "1")           # deep copy: rules are untouched
        with self.assertRaises(SystemExit):
            best_config(R, "candidates/y/Other.gguf", "ae-llama")


if __name__ == "__main__":
    unittest.main()
