"""Council r5 item 6: whole small expert layers on GPU0 (config knob `expert_gpu_layers`).

The 13 smallest expert layers of GPU0's range 0-25 on the Flash-Next IQ3_XXS (1, 3, 5, 6, 7, 9, 10, 11, 13, 14, 16, 19, 25;
8.39 GiB) follow their layer onto GPU0: the launch emits one -ot for the remaining CPU layers in place of --n-cpu-moe 42,
the planner counts them in GPU0's fit, the C1 record / live_run prewarm count them as gpu_experts. Real-header cases are
read-only and skip when the model is not on disk."""
import copy, json, os, re, subprocess, sys, tempfile, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from ae import c1, planner   # noqa: E402
from ae.launch import cpu_expert_layers, cpu_moe_args, server_argv   # noqa: E402
from ae.rustbin import find as find_bin   # noqa: E402

MODELS_ROOT = "/srv/noevia-models"
FNIQ3 = "candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
FN_ABS = os.path.join(MODELS_ROOT, FNIQ3)
IQ3_KEY = "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-061599"
SET = [1, 3, 5, 6, 7, 9, 10, 11, 13, 14, 16, 19, 25]
MOVED = 9_004_646_400          # bytes of the 13 layers' routed experts (experts.tsv and the GGUF header agree)
OT = ("blk\\.(0|2|4|8|12|15|17|18|20|21|22|23|24|26|27|28|29|30|31|32|33|34|35|36|37|38|39|40|41)"
      "\\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU")
# llama.cpp --n-cpu-moe N: one override per layer i < N, pattern blk\.<i>\.ffn_(up|down|gate|gate_up)_(ch|)exps
NCM_PATTERN = "blk\\.{}\\.ffn_(up|down|gate|gate_up)_(ch|)exps"


def on_disk():
    return os.path.exists(FN_ABS)


class TestLaunch(unittest.TestCase):
    def test_ot_in_place_of_n_cpu_moe(self):
        cfg = {"n_cpu_moe": 42, "expert_gpu_layers": SET}
        self.assertEqual(cpu_moe_args(cfg), ["-ot", OT])
        self.assertEqual(cpu_expert_layers(cfg), [i for i in range(42) if i not in SET])
        self.assertEqual(cpu_moe_args({"n_cpu_moe": 42}), ["--n-cpu-moe", "42"])
        self.assertEqual(cpu_moe_args({"n_cpu_moe": 42, "expert_gpu_layers": []}), ["--n-cpu-moe", "42"])
        self.assertEqual(cpu_moe_args({"n_cpu_moe": 0, "expert_gpu_layers": SET}), [])
        self.assertEqual(cpu_moe_args({"n_cpu_moe": 3, "expert_gpu_layers": [0, 1, 2]}), [])

    @unittest.skipUnless(on_disk(), "Flash-Next IQ3_XXS not on disk")
    def test_ot_matches_exactly_the_remaining_cpu_layers(self):
        """The -ot pattern selects the same tensors as llama.cpp's own per-layer --n-cpu-moe patterns for the CPU set
        (std::regex_search, ECMAScript; these patterns use nothing where Python re differs)."""
        from ae.gguf import read_gguf
        names = [t.name for t in read_gguf(FN_ABS).tensors]
        pat = re.compile(OT.rsplit("=", 1)[0])
        keep = [i for i in range(42) if i not in SET]
        ncm = [re.compile(NCM_PATTERN.format(i)) for i in keep]
        got = {n for n in names if pat.search(n)}
        want = {n for n in names if any(p.search(n) for p in ncm)}
        self.assertEqual(got, want)
        self.assertEqual(len(got), 3 * len(keep))       # gate, up, down per layer (no merged gate_up in this model)
        self.assertFalse(any(n.startswith(f"blk.{l}.") for n in got for l in SET))

    def test_rust_launch_same_argv(self):
        b = find_bin("ae-launch")
        if not os.path.exists(b):
            self.skipTest("rust ae-launch not built")
        with open(os.path.join(ROOT, "rules.json")) as f:
            rules = json.load(f)
        base = copy.deepcopy(rules["measured_best"][IQ3_KEY]["config"])
        base.setdefault("engine", "llamacpp")
        for knob in (None, SET, [0, 1, 2, 41], list(range(42))):
            cfg = dict(base, expert_gpu_layers=knob) if knob is not None else dict(base)
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                json.dump({"config": cfg, "images": rules["images"], "alias": "qa-alias"}, f)
            py = " ".join(server_argv(cfg, rules["images"], "ae-x", 18299, "qa-alias"))
            rs = subprocess.run([b, f.name, "--port", "18299", "--name", "ae-x", "--print"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
            os.unlink(f.name)
            self.assertEqual(rs, py, knob)
            self.assertEqual("--n-cpu-moe" in py, not knob, knob)
        self.assertIn(" -ot " + OT + " ", " ".join(server_argv(dict(base, expert_gpu_layers=SET), rules["images"],
                                                                   "ae-x", 18299)) + " ")


class TestRecords(unittest.TestCase):
    @unittest.skipUnless(on_disk(), "Flash-Next IQ3_XXS not on disk")
    def test_c1_class_ranges_count_the_set_as_gpu_experts(self):
        def total(d, cls):
            return sum(n for classes in d.values() for _, n in classes.get(cls, []))
        a = c1.class_ranges(FN_ABS, 42)
        b = c1.class_ranges(FN_ABS, 42, cpu_expert_layers({"n_cpu_moe": 42, "expert_gpu_layers": SET}))
        self.assertEqual(total(b, "gpu_experts") - total(a, "gpu_experts"), MOVED)
        self.assertEqual(total(a, "cpu_experts") - total(b, "cpu_experts"), MOVED)
        self.assertEqual(c1.class_ranges(FN_ABS, 42, list(range(42))), a)

    def test_live_run_prewarm_from_frozen_ot_flags(self):
        import live_run as lr
        m = {"gguf": "x.gguf", "flags": ["-ngl", "99"] + cpu_moe_args({"n_cpu_moe": 42, "expert_gpu_layers": SET})}
        spec = ",".join(str(i) for i in range(42) if i not in SET)
        self.assertEqual(lr.ot_cpu_expert_layers(m["flags"]), [i for i in range(42) if i not in SET])
        self.assertEqual(lr.prewarm_for(["c", "prewarm", "--gguf", "", "--rank", "r", "--n-cpu-moe", "42"], m),
                         ["c", "prewarm", "--gguf", "/srv/noevia-models/x.gguf", "--rank", "r", "--n-cpu-moe", "42",
                          "--cpu-expert-layers", spec])
        self.assertEqual(lr.drop_gpu_pages_argv("c", m)[-2:], ["--cpu-expert-layers", spec])
        # frozen flags with --n-cpu-moe only: unchanged argv
        self.assertEqual(lr.prewarm_for(["c", "residency", "--gguf", "", "--n-cpu-moe", "42"],
                                        {"gguf": "x", "flags": ["--n-cpu-moe", "34"]}),
                         ["c", "residency", "--gguf", "/srv/noevia-models/x", "--n-cpu-moe", "34"])
        self.assertIsNone(lr.ot_cpu_expert_layers(["-ot", "blk\\.3\\.ffn_up_exps=SYCL0"]))

    def test_cachectl_cli_explicit_set(self):
        b = find_bin("cachectl")
        if not (os.path.exists(b) and on_disk()):
            self.skipTest("cachectl not built or Flash-Next not on disk")
        run = lambda *a: json.loads(subprocess.run([b, "classes", "--gguf", FN_ABS, *a], capture_output=True,   # noqa: E731
                                                   text=True, timeout=60, check=True).stdout)
        a = run("--n-cpu-moe", "42")
        spec = ",".join(str(i) for i in cpu_expert_layers({"n_cpu_moe": 42, "expert_gpu_layers": SET}))
        c = run("--n-cpu-moe", "42", "--cpu-expert-layers", spec)
        self.assertEqual(a["n_cpu_moe"], 42)
        self.assertEqual(c["cpu_expert_layers"], "0,2,4,8,12,15,17-18,20-24,26-41")
        self.assertEqual(c["bytes"]["gpu_experts"] - a["bytes"]["gpu_experts"], MOVED)
        self.assertEqual(run("--cpu-expert-layers", "0-41"), a)


@unittest.skipUnless(on_disk(), "Flash-Next IQ3_XXS not on disk")
class TestPlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ae.cli import ctx_objects
        from ae.model import load_profile
        cls.rules, cls.hw = ctx_objects()
        cls.m = load_profile(FN_ABS)
        cls.cfg = planner.base_config(cls.m, FNIQ3, 65536, cls.rules)
        cls.cfg.update({k: copy.deepcopy(v) for k, v in cls.rules.data["measured_best"][IQ3_KEY]["config"].items()
                        if k not in planner.MEASURED_BEST_VOLATILE})
        cls.cfg["ctx"] = 65536

    def test_golden_gpu0_fit(self):
        """GPU0 gains exactly the 13 layers' expert bytes; GPU1 and the KV do not move; the CPU-expert bytes drop by
        the same amount (27.59 GB, inside the RAM budget, so nothing streams from NVMe any more)."""
        p0, f0 = planner.placement(self.m, self.hw, self.cfg, self.rules)
        p1, f1 = planner.placement(self.m, self.hw, dict(self.cfg, expert_gpu_layers=SET), self.rules)
        self.assertEqual(sum(self.m.expert_bytes_per_layer[l] for l in SET), MOVED)
        self.assertEqual(p1.gpu_expert_bytes[0] - p0.gpu_expert_bytes[0], MOVED)
        self.assertEqual(p1.gpu_bytes[0] - p0.gpu_bytes[0], MOVED)
        self.assertEqual((p1.gpu_bytes[1], p1.gpu_expert_bytes[1], p1.kv_bytes), (p0.gpu_bytes[1], p0.gpu_expert_bytes[1], p0.kv_bytes))
        self.assertEqual(f1.per_gpu[0]["total"] - f0.per_gpu[0]["total"], MOVED)
        self.assertEqual(f1.per_gpu[1], f0.per_gpu[1])
        self.assertEqual(p1.cpu_expert_bytes, 27_590_656_000)
        self.assertEqual(p1.nvme_expert_bytes, 0)
        self.assertLessEqual(f1.per_gpu[0]["total"], f1.per_gpu[0]["usable"])
        # layers above n_cpu_moe in the knob change nothing (they are on their card already)
        p2, _ = planner.placement(self.m, self.hw, dict(self.cfg, expert_gpu_layers=SET + [44, 47]), self.rules)
        self.assertEqual(p2.gpu_bytes, p1.gpu_bytes)

    def test_rust_parity(self):
        """Python vs Rust plan with the knob in the measured-best entry (measured-best variant first, its physics
        placement from the knob) and the unchanged plan without it."""
        from ae import rust_plan
        from ae.rules import Rules
        sys.path.insert(0, os.path.join(ROOT, "tests"))
        from test_rust_plan import diffs, ensure_binary
        why = ensure_binary()
        if why:
            self.skipTest(why)
        data = copy.deepcopy(self.rules.data)
        data["measured_best"][IQ3_KEY]["config"]["expert_gpu_layers"] = SET
        knob = Rules(data)
        for rules, name in ((self.rules, "as-is"), (knob, "knob")):
            for ctx in (16384, 32768):
                py = json.loads(json.dumps(planner.plan(self.m, self.hw, FNIQ3, rules, ctx=ctx), default=str))
                rs = rust_plan.plan(self.m, self.hw, FNIQ3, rules, ctx=ctx)
                self.assertEqual(diffs(py, rs), [], (name, ctx))
                v = py["variants"][0]
                self.assertTrue(v["label"].endswith("/measured-best"), (name, ctx))
                self.assertEqual(v.get("expert_gpu_layers"), SET if name == "knob" else None)


if __name__ == "__main__":
    unittest.main()
