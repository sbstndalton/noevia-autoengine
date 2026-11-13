"""The Rust ae-plan must produce the same plan JSON as ae/planner.py (via ae/cli.do_plan) for every model/ctx input
we have recorded (state/plans, state/iterations/*/plan.json) plus every model GGUF on disk, on the recorded hardware and
two synthetic ones. Canonical comparison: key order ignored, numbers equal to 1e-9. Also: the GGUF reader and the model
profile on the real files (header only), config ids, native hardware probe, and the saved-plan document."""
import copy, glob, json, math, os, subprocess, sys, tempfile, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ae.cli import do_plan, ctx_objects, reference_for, MODELS_ROOT   # noqa: E402
from ae.gguf import read_gguf    # noqa: E402
from ae.model import load_profile   # noqa: E402
from ae.planner import config_id    # noqa: E402
from ae.probe import Hardware, probe    # noqa: E402
from ae.rules import Rules    # noqa: E402
BIN = os.path.join(ROOT, "rust", "ae-plan", "target", "release", "ae-plan")
SKIP_NAMES = ("mmproj", "mtp-", "embedding", "nomic", "rerank", "speculator", "dflash", "dspark")
TOL = 1e-9


def jload(p):
    with open(p) as f:
        return json.load(f)


def rel(p):
    return os.path.relpath(p, MODELS_ROOT)


def diffs(a, b, path=""):
    """Canonical JSON diff: numbers to TOL (int == float), dict key order ignored, bools distinct from numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return [] if a is b else [f"{path}: {a!r} != {b!r}"]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        ok = a == b or (math.isfinite(a) and math.isfinite(b) and abs(a - b) <= TOL * max(1.0, abs(a), abs(b)))
        return [] if ok else [f"{path}: {a!r} != {b!r}"]
    if type(a) is not type(b):
        return [f"{path}: {type(a).__name__} {str(a)[:60]!r} vs {type(b).__name__} {str(b)[:60]!r}"]
    if isinstance(a, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k}: only in {'rust' if k not in a else 'python'}")
            else:
                out += diffs(a[k], b[k], f"{path}.{k}")
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: len {len(a)} vs {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in diffs(x, y, f"{path}[{i}]")]
    return [] if a == b else [f"{path}: {a!r:.80} != {b!r:.80}"]


def recorded_inputs():
    """(gguf_rel, ctx or None) from every recorded plan."""
    seen = []
    for p in sorted(glob.glob(os.path.join(ROOT, "state", "plans", "*.json"))):
        d = jload(p)
        seen.append((d["gguf"], d.get("ctx"), os.path.basename(p)))
    for p in sorted(glob.glob(os.path.join(ROOT, "state", "iterations", "*", "plan.json"))):
        d = jload(p)
        for m in d.get("models", []):
            seen.append((m["gguf"], (m.get("config") or {}).get("ctx"), os.path.relpath(p, ROOT)))
    return seen


def disk_models():
    out = []
    for p in sorted(glob.glob(os.path.join(MODELS_ROOT, "models", "*", "*.gguf")) +
                    glob.glob(os.path.join(MODELS_ROOT, "candidates", "*", "*.gguf")) +
                    glob.glob(os.path.join(MODELS_ROOT, "candidates", "hf-downloads", "*", "*.gguf")) +
                    glob.glob(os.path.join(MODELS_ROOT, "candidates", "hf-downloads", "*", "*", "*.gguf"))):
        n = os.path.basename(p).lower()
        if any(s in n for s in SKIP_NAMES) or ("-of-" in n and "-00001-of-" not in n):
            continue
        out.append(rel(p))
    return out


def hardware_variants(base: Hardware, tmp: str):
    """The host as probed, a measured-bandwidth host with a smaller RAM, and a host with two 24 GiB cards."""
    d = base.to_dict()
    v2 = copy.deepcopy(d)
    v2["gpus"][0]["mem_bw_meas_gbs"] = 198.5
    v2["gpus"][1]["mem_bw_meas_gbs"] = 187.25
    v2["ram_total"] = 48 * (1 << 30)
    v2["ram_bw_gbs"] = 61.4
    v3 = copy.deepcopy(d)
    for g in v3["gpus"]:                     # two 24 GiB cards: the one-card and tensor layouts for bigger models
        g["vram_bytes"] = 24 * (1 << 30)
    v3["gpus"][1]["pcie_meas_gbs"] = 12.5
    out = []
    for name, doc in (("host", d), ("measured-small-ram", v2), ("big-vram", v3)):
        doc.pop("fingerprint", None)
        f = os.path.join(tmp, f"hw-{name}.json")
        with open(f, "w") as fh:
            json.dump(doc, fh)
        out.append((name, f, Hardware.from_dict(doc)))
    return out


def run_rs(*args, check=True, env=None):
    r = subprocess.run([BIN, *args, "--root", ROOT], capture_output=True, text=True, timeout=120,
                       env=None if env is None else {**os.environ, **env})
    if check and r.returncode:
        raise AssertionError(f"ae-plan {args}: {r.stderr[:600]}")
    return r


@unittest.skipUnless(os.path.exists(BIN), "rust ae-plan not built (cargo build --release in rust/ae-plan)")
class TestRustPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules, cls.hw = ctx_objects()
        cls.tmp = tempfile.mkdtemp(prefix="ae-rs-plan-")
        cls.hws = hardware_variants(cls.hw, cls.tmp)

    def plan_pair(self, g, ctx, use_ref, hwf, hw):
        py = json.loads(json.dumps(do_plan(g, ctx, use_ref, self.rules, hw), default=str))
        args = ["plan", g, "--hw", hwf] + (["--ctx", str(ctx)] if ctx else []) + ([] if use_ref else ["--no-reference"])
        rs = json.loads(run_rs(*args).stdout)
        return py, rs

    # ---- the plan itself
    def test_plans_match(self):
        inputs, skipped = [], []
        for g, ctx, src in recorded_inputs():
            (inputs if os.path.exists(os.path.join(MODELS_ROOT, g)) else skipped).append((g, ctx, src))
        recorded_ok = {(g, c) for g, c, _ in inputs}
        for g in disk_models():
            for ctx in (None, 8192, 65536):
                recorded_ok.add((g, ctx))
        n, paths, engines, bad, roles, layouts = 0, set(), set(), [], set(), set()
        for (g, ctx) in sorted(recorded_ok, key=lambda x: (x[0], x[1] or 0)):
            for hname, hwf, hw in self.hws:
                for use_ref in (True, False):
                    if hname != "host" and use_ref and ctx is not None:
                        continue            # the other hosts: default ctx and the no-reference path only, for speed
                    py, rs = self.plan_pair(g, ctx, use_ref, hwf, hw)
                    d = diffs(py, rs)
                    n += 1
                    if d:
                        bad.append((g, ctx, hname, use_ref, d[:6]))
                    for v in py["variants"]:
                        engines.add(v["engine"])
                        layouts.add(v["label"].split("/")[1].split("+")[0] if "/" in v["label"] else v["label"])
                    for c in py["candidates"]:
                        roles.add(c["role"].split(":")[0])
                    if py.get("strata"):
                        paths.add("strata-option")
                    if py.get("inferssd"):
                        paths.add("inferssd-option")
        self.assertEqual(bad[:3], [], f"{len(bad)} of {n} plans differ")
        self.assertGreater(n, 10)
        self.assertGreater(len(recorded_ok), 10)
        self.assertTrue({"llamacpp", "strata-q36"} <= engines, engines)      # variant-level engine paths
        self.assertEqual({"strata-option", "inferssd-option"}, paths)        # report-only paths
        self.assertTrue({"one-card", "layer", "tiered"} <= layouts, layouts)
        print(f"\nparity: {n} plan comparisons over {len(recorded_ok)} model/ctx inputs; recorded inputs skipped "
              f"(model file absent): {sorted({g for g, _, _ in skipped})}; engines {sorted(engines)}; layouts "
              f"{sorted(layouts)}; roles {sorted(roles)}")

    def test_recorded_plans_cover_every_engine_path(self):
        """Every recorded state/plans/*.json input that exists on disk, on the recorded hardware, with its recorded ctx."""
        hname, hwf, hw = self.hws[0]
        n = 0
        for g, ctx, src in recorded_inputs():
            if not os.path.exists(os.path.join(MODELS_ROOT, g)):
                continue
            py, rs = self.plan_pair(g, ctx, True, hwf, hw)
            self.assertEqual(diffs(py, rs), [], src)
            n += 1
        self.assertGreater(n, 10)

    def test_strata_variants_present(self):
        hname, hwf, hw = self.hws[0]
        g = "models/qwen36/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
        if not os.path.exists(os.path.join(MODELS_ROOT, g)):
            self.skipTest("qwen36 not on disk")
        py, rs = self.plan_pair(g, None, False, hwf, hw)
        self.assertTrue(any(v["engine"].startswith("strata") for v in rs["variants"]))
        self.assertEqual(diffs(py, rs), [])

    # ---- draft discovery (DFlash / DSpark / EAGLE3 / attached MTP / n-gram) on a throw-away models tree
    def test_draft_discovery_on_fake_tree(self):
        import ae.cli, ae.planner
        real = {"qwen": os.path.join(MODELS_ROOT, "models", "Qwen3.5-9B-UD-Q4_K_XL", "Qwen3.5-9B-UD-Q4_K_XL.gguf"),
                "gemma": os.path.join(MODELS_ROOT, "models", "gemma-4-12b-it-qat-q4_0", "gemma-4-12b-it-qat-q4_0.gguf")}
        if not all(os.path.exists(p) for p in real.values()):
            self.skipTest("reference models not on disk")
        root = os.path.join(self.tmp, "models-root")
        for d in ("models/qwen", "models/coder", "candidates/q9/sub", "candidates/other"):
            os.makedirs(os.path.join(root, d))
        os.symlink(real["qwen"], os.path.join(root, "models/qwen/Qwen3.5-9B-UD-Q4_K_XL.gguf"))
        os.symlink(real["gemma"], os.path.join(root, "models/coder/Gemma-Coder-it-q4_0.gguf"))
        for f, n in (("models/qwen/mtp-Qwen3.5-9B-Q4_0.gguf", 1234), ("models/qwen/draft-model-DFlash-bf16.gguf", 4321),
                     ("models/qwen/some.dspark.gguf", 55), ("models/qwen/.hidden-dflash.gguf", 7),
                     ("candidates/q9/Qwen3.5-9B-eagle3-F16.gguf", 999), ("candidates/q9/sub/Qwen3.5_9B-dflash-Q8.gguf", 777),
                     ("candidates/other/unrelated-model-eagle3.gguf", 31), ("candidates/other/Qwen3.5-9B-UD-notes.gguf", 5)):
            with open(os.path.join(root, f), "wb") as fh:
                fh.write(b"\0" * n)
        old = ae.planner.MODELS_ROOT, ae.cli.MODELS_ROOT
        ae.planner.MODELS_ROOT = ae.cli.MODELS_ROOT = root
        try:
            hname, hwf, hw = self.hws[0]
            kinds = set()
            for g in ("models/qwen/Qwen3.5-9B-UD-Q4_K_XL.gguf", "models/coder/Gemma-Coder-it-q4_0.gguf"):
                for ctx in (None, 16384):
                    py = json.loads(json.dumps(do_plan(g, ctx, False, self.rules, hw), default=str))
                    args = ["plan", g, "--hw", hwf, "--no-reference"] + (["--ctx", str(ctx)] if ctx else [])
                    rs = json.loads(run_rs(*args, env={"AE_MODELS_ROOT": root}).stdout)
                    self.assertEqual(diffs(py, rs), [], (g, ctx))
                    kinds |= {v["spec"]["type"] for v in py["variants"] if v.get("spec")}
        finally:
            ae.planner.MODELS_ROOT, ae.cli.MODELS_ROOT = old
        self.assertTrue({"draft-mtp", "draft-eagle3", "draft-dflash", "draft-dspark", "ngram-simple"} <= kinds, kinds)

    # ---- the drop-in shim (ae/rust_plan.py): planner.plan / planner.predict / cli.do_plan via the binary
    def test_shim_matches_planner_api(self):
        from ae import planner, rust_plan
        from ae.cli import reference_for as ref_for
        hname, hwf, hw = self.hws[0]
        n = 0
        for g in ("models/Qwen3.5-9B-UD-Q4_K_XL/Qwen3.5-9B-UD-Q4_K_XL.gguf", "models/qwen36/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
                  "candidates/hf-downloads/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf",
                  "candidates/hf-downloads/qwen3.8-flash-next-q4/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"):
            if not os.path.exists(os.path.join(MODELS_ROOT, g)):
                continue
            m = load_profile(os.path.join(MODELS_ROOT, g))
            ref = ref_for(self.rules, m, g)
            for kw in ({}, {"ctx": 16384}, {"reference": ref, "ctx": (ref or {}).get("ctx")}, {"available_images": ["combo", "prod"]},
                       {"budget": 2}):
                if "reference" in kw and ref is None:
                    continue
                py = json.loads(json.dumps(planner.plan(m, hw, g, self.rules, **kw), default=str))
                rs = rust_plan.plan(m, hw, g, self.rules, **kw)
                self.assertEqual(diffs(py, rs), [], (g, kw.keys()))
                n += 1
            best = py["candidates"][-1]
            cfg = {k: v for k, v in best.items() if k not in ("label", "predicted", "role")}
            self.assertEqual(diffs(planner.predict(m, hw, cfg, self.rules), rust_plan.predict(m, hw, cfg, self.rules)), [], g)
            self.assertEqual(diffs(json.loads(json.dumps(do_plan(g, None, True, self.rules, hw), default=str)),
                                   rust_plan.do_plan(g, None, True, self.rules, hw)), [], g)
        self.assertGreater(n, 8)

    # ---- the saved document (ae plan --save)
    def test_saved_doc_matches(self):
        from ae.cli import save_plan
        import ae.cli as cli
        hname, hwf, hw = self.hws[0]
        for g in disk_models()[:6]:
            py = do_plan(g, None, True, self.rules, hw)
            doc = {k: v for k, v in py.items() if k != "variants"}
            doc["variants_ranked"] = [{"label": v["label"], "predicted": v["predicted"]} for v in py["variants"]]
            out = os.path.join(self.tmp, "saved.json")
            run_rs("plan", g, "--hw", hwf, "--out", out)
            self.assertEqual(diffs(json.loads(json.dumps(doc, default=str)), jload(out)), [], g)

    # ---- GGUF reader and model profile on the real files (header only)
    def test_gguf_reader_real_files(self):
        files = sorted(glob.glob(os.path.join(MODELS_ROOT, "candidates", "hf-downloads", "*", "*.gguf")) +
                       glob.glob(os.path.join(MODELS_ROOT, "candidates", "hf-downloads", "*", "*", "*.gguf")))
        files = [f for f in files if "-of-" not in f or "-00001-of-" in f]
        self.assertGreater(len(files), 3, "no real model files under candidates/hf-downloads")
        for f in files:
            g = read_gguf(f)
            rs = json.loads(run_rs("gguf", f).stdout)
            py_kv = {k: v for k, v in g.kv.items() if not (isinstance(v, float) and not math.isfinite(v))}
            rs_kv = {k: v for k, v in rs["kv"].items() if k in py_kv}
            self.assertEqual(diffs(json.loads(json.dumps(py_kv)), rs_kv), [], f)
            self.assertEqual(rs["version"], g.version)
            self.assertEqual(rs["paths"], g.paths)
            self.assertEqual(rs["file_bytes"], g.file_bytes)
            self.assertEqual(len(rs["tensors"]), len(g.tensors), f)
            for a, b in zip(g.tensors, rs["tensors"]):
                self.assertEqual((a.name, list(a.shape), a.ggml_type, a.offset, a.nbytes, a.shard, a.data_start, a.type_name),
                                 (b["name"], b["shape"], b["ggml_type"], b["offset"], b["nbytes"], b["shard"], b["data_start"], b["type_name"]), f)

    def test_model_profile_real_files(self):
        n = 0
        for g in disk_models():
            py = json.loads(json.dumps(load_profile(os.path.join(MODELS_ROOT, g)).to_dict()))
            rs = json.loads(run_rs("profile", g).stdout)
            self.assertEqual(diffs(py, rs), [], g)
            n += 1
        self.assertGreater(n, 5)

    def test_gguf_reader_rejects_junk(self):
        f = os.path.join(self.tmp, "junk.gguf")
        with open(f, "wb") as fh:
            fh.write(b"NOTGGUF" + b"\0" * 64)
        r = run_rs("gguf", f, check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not a GGUF", r.stderr)
        with open(f, "wb") as fh:
            fh.write(b"GGUF\x03\x00\x00\x00" + b"\x01" + b"\0" * 7)
        self.assertNotEqual(run_rs("gguf", f, check=False).returncode, 0)     # truncated

    # ---- config ids and the native hardware probe
    def test_config_ids_match(self):
        hname, hwf, hw = self.hws[0]
        py = do_plan("models/Qwen3.5-9B-UD-Q4_K_XL/Qwen3.5-9B-UD-Q4_K_XL.gguf", None, True, self.rules, hw)
        cfgs = py["variants"] + py["candidates"] + [{"é": 1.5e-7, "b": [1, 2.0, None, True], "a": "x\"y\n", "c": 1e16}]
        for i, c in enumerate(cfgs):
            f = os.path.join(self.tmp, f"cfg{i}.json")
            with open(f, "w") as fh:
                json.dump(c, fh)
            self.assertEqual(run_rs("config-id", f).stdout.strip(), config_id(c), c.get("label"))

    def test_native_probe_matches_python(self):
        py = probe(os.path.join(ROOT, "state")).to_dict()
        rs = json.loads(run_rs("probe").stdout)
        self.assertEqual(py["fingerprint"], rs["fingerprint"])
        for d in (py, rs):                       # MemAvailable moves between the two reads; the rest must agree
            d.pop("ram_available", None), d.pop("probed_at", None), d.pop("notes", None), d.pop("ram_total", None)
        self.assertEqual(diffs(py, rs), [])


if __name__ == "__main__":
    unittest.main()
