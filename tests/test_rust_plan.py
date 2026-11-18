"""The Rust ae-plan must produce the same plan JSON as ae/planner.py (via ae/cli.do_plan) for every model/ctx input
we have recorded (state/plans, state/iterations/*/plan.json) plus every model GGUF on disk, on the recorded hardware and
two synthetic ones. Canonical comparison: key order ignored, numbers equal to 1e-9. Also: the GGUF reader and the model
profile on the real files (header only), config ids, native hardware probe, and the saved-plan document."""
import copy, glob, json, math, os, shutil, subprocess, sys, tempfile, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ae.cli import do_plan, ctx_objects, reference_for, MODELS_ROOT   # noqa: E402
from ae.gguf import read_gguf    # noqa: E402
from ae.model import load_profile   # noqa: E402
from ae.planner import config_id    # noqa: E402
from ae.probe import Hardware, probe    # noqa: E402
from ae.rules import Rules    # noqa: E402
CRATE = os.path.join(ROOT, "rust", "ae-plan")
from ae.rustbin import find as find_bin   # noqa: E402
BIN = find_bin("ae-plan")    # shared cargo target dir on the models SSD (host cargo shim) or the in-tree target/
DEVRUN = os.path.expanduser("~/bin/devrun")
SKIP_NAMES = ("mmproj", "mtp-", "embedding", "nomic", "rerank", "speculator", "dflash", "dspark")
TOL = 1e-9
FNIQ3 = "candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
FN_MTP = "candidates/hf-downloads/qwen3.8-flash-next/MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf"
Q27V31 = "candidates/hf-downloads/qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf"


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
    """The host as probed, a measured-bandwidth host with a smaller RAM, a host with two 24 GiB cards, and GPU0 alone."""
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
    v4 = copy.deepcopy(d)                    # GPU0 only (production): single-device layouts, no second card indexed
    v4["gpus"] = [g for g in v4["gpus"] if g["index"] == 0]
    out = []
    for name, doc in (("host", d), ("measured-small-ram", v2), ("big-vram", v3), ("gpu0-only", v4)):
        doc.pop("fingerprint", None)
        f = os.path.join(tmp, f"hw-{name}.json")
        with open(f, "w") as fh:
            json.dump(doc, fh)
        out.append((name, f, Hardware.from_dict(doc)))
    return out


def crate_sources():
    out = [os.path.join(CRATE, "Cargo.toml")] + ([os.path.join(CRATE, "Cargo.lock")] if os.path.exists(os.path.join(CRATE, "Cargo.lock")) else [])
    for d, _, fs in os.walk(os.path.join(CRATE, "src")):
        out += [os.path.join(d, f) for f in fs]
    return out


def stale_sources():
    """Crate sources newer than the release binary (every source when the binary is absent)."""
    if not os.path.exists(BIN):
        return crate_sources()
    t = os.path.getmtime(BIN)
    return [f for f in crate_sources() if os.path.getmtime(f) > t]


def ensure_binary():
    """Build the release binary when it is missing or older than its sources (cargo via ~/bin/devrun when present).
    Returns a skip reason only when cargo is not installed; a failed build or a binary that is still stale fails."""
    global BIN
    if not stale_sources():
        return None
    cargo = shutil.which("cargo") or next((p for p in (os.path.expanduser("~/.cargo/bin/cargo"),) if os.path.exists(p)), None)
    if cargo is None:
        if os.path.exists(BIN):
            raise AssertionError(f"ae-plan binary is stale (newer: {stale_sources()[:3]}) and cargo is not installed")
        return "cargo not installed and rust ae-plan not built"
    cmd = ([DEVRUN] if os.path.exists(DEVRUN) else []) + [cargo, "build", "--release", "--quiet"]
    r = subprocess.run(cmd, cwd=CRATE, capture_output=True, text=True, timeout=1500)
    if r.returncode:
        raise AssertionError(f"cargo build --release failed: {r.stderr[-1500:]}")
    BIN = find_bin("ae-plan")
    from ae import rust_plan
    rust_plan.BIN = BIN
    left = stale_sources()
    if left:
        raise AssertionError(f"ae-plan binary still older than {left[:3]} after cargo build")
    return None


RULE_OVERRIDES = (
    # (name, facts to set): each exercises a planner branch the shipped rules.json leaves off
    ("try-kv-only-split", {"try_kv_only_split": True}),
    ("no-one-gpu-weights-rule", {"one_gpu_weights_rule": False}),   # dense two-card tensor layout; fitting models fall back
    ("no-mtp-on-tiered", {"mtp_on_tiered": False}),
    ("kv-fallback", {"one_gpu_weights_rule": False, "try_kv_only_split": False, "require_both_gpus": True}),
    # nothing fits a card: the KV fallback tries kv-f16-ram, then kv-q8_0 (which cannot fit where f16-ram did not:
    # KV in RAM leaves only weights + compute on the card), and the plan ends up empty or SSD-tiered only
    ("nothing-fits", {"vram_usable_gib": 1.0}),
)


def overridden_rules(rules: Rules, facts: dict) -> Rules:
    data = copy.deepcopy(rules.data)
    for k, v in facts.items():
        f = data.setdefault("facts", {}).get(k)
        if isinstance(f, dict) and "value" in f:
            f["value"] = v
        else:
            data["facts"][k] = {"value": v, "src": "tests/test_rust_plan.py override"}
    return Rules(data)


def run_rs(*args, check=True, env=None):
    r = subprocess.run([BIN, *args, "--root", ROOT], capture_output=True, text=True, timeout=120,
                       env=None if env is None else {**os.environ, **env})
    if check and r.returncode:
        raise AssertionError(f"ae-plan {args}: {r.stderr[:600]}")
    return r


IQ3_KEY = "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-061599"


class TestRustPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        why = ensure_binary()
        if why:
            raise unittest.SkipTest(why)
        # the oracle is the Python planner, even though ae.cli/ae.iterate now plan through ae-plan (plan_backend)
        from ae import cli, planner
        cls._cli_plan, cli.plan = cli.plan, planner.plan
        cls.addClassCleanup(setattr, cli, "plan", cls._cli_plan)
        cls.rules, cls.hw = ctx_objects()
        # the Flash-Next measured_best image moves with learn()/ship commits (0618: ae-llama-m615)
        cls.fn_mb_img = cls.rules.data["measured_best"]["Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-061599"]["config"]["image"]
        cls.tmp = tempfile.mkdtemp(prefix="ae-rs-plan-")
        cls.hws = hardware_variants(cls.hw, cls.tmp)

    def plan_pair(self, g, ctx, use_ref, hwf, hw, rules=None, rules_file=None):
        py = json.loads(json.dumps(do_plan(g, ctx, use_ref, rules or self.rules, hw), default=str))
        args = ["plan", g, "--hw", hwf] + (["--ctx", str(ctx)] if ctx else []) + ([] if use_ref else ["--no-reference"])
        rs = json.loads(run_rs(*args, *(["--rules", rules_file] if rules_file else [])).stdout)
        return py, rs

    # ---- the binary is current
    def test_binary_not_older_than_sources(self):
        self.assertEqual(stale_sources(), [])

    # ---- rule flags the shipped rules.json leaves off (written to temp files, handed over with --rules)
    def test_trim_under_tensor_split_needs_the_image_feature(self):
        """0616 / lead 23:49Z: the trimmed MTP head under tensor split only on images with mtp_trim_tensor (trimts),
        never on older images (017a chunk assert); Python and Rust agree."""
        g = next((m for m in disk_models() if "Qwen3.8-27B-UD-Q4_K_XL" in m), None)
        if g is None:
            self.skipTest("27B GGUF not on disk")
        hname, hwf, hw = self.hws[0]
        py, rs = self.plan_pair(g, None, False, hwf, hw)
        self.assertEqual(diffs(py, rs), [])
        feats = {k: (v.get("features") or {}) for k, v in self.rules.images.items()}
        seen = {True: 0, False: 0}
        for v in py["variants"]:
            sp = v.get("spec") or {}
            if v.get("split_mode") != "tensor" or sp.get("type") != "draft-mtp" or sp.get("model") or \
                    not feats.get(v.get("image"), {}).get("mtp_trim"):                  # built-in head only
                continue
            has = bool(feats[v["image"]].get("mtp_trim_tensor"))
            self.assertEqual("LLAMA_MTP_DRAFT_VOCAB" in (v.get("env") or {}), has, (v["label"], v.get("env")))
            seen[has] += 1
        self.assertGreater(seen[True], 0, "no tensor-split MTP variant on a trimts image")

    def test_plans_match_with_rule_overrides(self):
        models = disk_models()
        self.assertGreater(len(models), 3)
        n, bad, seen, empty = 0, [], {}, 0
        for name, facts in RULE_OVERRIDES:
            rules = overridden_rules(self.rules, facts)
            rf = os.path.join(self.tmp, f"rules-{name}.json")
            with open(rf, "w") as fh:
                json.dump(rules.data, fh)
            labels = set()
            for g in models:
                for ctx in (None, 131072):
                    for hname, hwf, hw in self.hws:
                        if hname == "measured-small-ram" and ctx is not None:
                            continue
                        py, rs = self.plan_pair(g, ctx, False, hwf, hw, rules, rf)
                        d = diffs(py, rs)
                        n += 1
                        if d:
                            bad.append((name, g, ctx, hname, d[:6]))
                        labels |= {v["label"] for v in py["variants"]}
                        empty += name == "nothing-fits" and not py["candidates"]
            seen[name] = labels
        self.assertEqual(bad[:3], [], f"{len(bad)} of {n} overridden-rules plans differ")
        # the branches the overrides exist for were actually taken
        self.assertTrue(any("/gpu0w-gpu1kv" in l for l in seen["try-kv-only-split"]), sorted(seen["try-kv-only-split"])[:20])
        self.assertTrue(any("/tensor" in l for l in seen["no-one-gpu-weights-rule"]), sorted(seen["no-one-gpu-weights-rule"])[:20])
        self.assertFalse(any("/tiered+" in l for l in seen["no-mtp-on-tiered"]), sorted(seen["no-mtp-on-tiered"]))
        self.assertTrue(any("/one-card/kv-" in l for l in seen["kv-fallback"]), sorted(seen["kv-fallback"])[:20])
        self.assertGreater(empty, 0, "no plan came out empty with nothing fitting a card")
        print(f"\nrule-override parity: {n} plan comparisons over {len(RULE_OVERRIDES)} rule sets; fallback labels "
              f"{sorted({l.split('/', 1)[1] for l in seen['kv-fallback'] if '/one-card/kv-' in l})}; "
              f"empty plans with nothing fitting: {empty}")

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
        self.assertTrue({"one-card", "layer", "tiered", "ssd-tier"} <= layouts, layouts)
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

    # ---- the SSD expert tier (ITERATIONS 025d) on the Phase 1 models
    def _ssd_rules_file(self, name, edit):
        data = copy.deepcopy(self.rules.data)
        edit(data)
        rf = os.path.join(self.tmp, f"rules-ssd-{name}.json")
        with open(rf, "w") as fh:
            json.dump(data, fh)
        return Rules(data), rf

    def test_measured_best_first_for_flash_next_iq3(self):
        """043a (ae-speed v1) beats every physics prediction for the IQ3_XXS: rules.measured_best is ranked first at
        ctx <= its 32K; above it (r5 item 1) it is planned at the requested ctx as measured-best@32768 (131072: through
        the 0513 measured_fit row on the host). The ssd-tier variant keeps its 025d shape."""
        if not os.path.exists(os.path.join(MODELS_ROOT, FNIQ3)):
            self.skipTest("Flash-Next IQ3_XXS not on disk")
        n = 0
        for hname, hwf, hw in self.hws:
            for ctx in (None, 8192, 131072):
                for use_ref in (True, False):
                    py, rs = self.plan_pair(FNIQ3, ctx, use_ref, hwf, hw)
                    self.assertEqual(diffs(py, rs), [], (hname, ctx, use_ref))
                    n += 1
                    best = next(c for c in py["candidates"] if c["role"] == "best-predicted")
                    if ctx == 131072:
                        self.assertFalse(any(v["label"].endswith("/measured-best") for v in py["variants"]))
                        if hname == "host":
                            self.assertEqual(best["label"], f"{self.fn_mb_img}/measured-best@32768")
                            # 0621 layout (-ts 42,7, draft on SYCL0) frees ~5 GiB on GPU1: the physics fit passes at 128K
                            self.assertEqual(best["predicted"]["fit_basis"], "physics")
                    else:
                        self.assertEqual(best["label"], f"{self.fn_mb_img}/measured-best", (hname, ctx))
                        self.assertEqual(py["variants"][0]["label"], f"{self.fn_mb_img}/measured-best")
        hname, hwf, hw = self.hws[0]
        py, _ = self.plan_pair(FNIQ3, None, True, hwf, hw)
        best = next(c for c in py["candidates"] if c["role"] == "best-predicted")
        # r3 item 4 (b), job 0621: all 42 CPU-expert layers on SYCL0 and the MTP draft there too
        want = {"image": self.fn_mb_img, "devices": [0, 1], "split_mode": "layer", "tensor_split": [42, 7], "n_cpu_moe": 42,
                "extra_args": ["--spec-draft-device", "SYCL0"],
                "ctx": 32768, "ubatch": 1024, "batch": 1024, "threads": 16, "no_warmup": True, "mem_limit_gb": 50,
                "spec": {"type": "draft-mtp", "model": FN_MTP, "n_max": 2, "bytes": 2786204800}}
        self.assertEqual({k: best[k] for k in want}, want)
        mb = self.rules.data["measured_best"][IQ3_KEY]["measured"]     # live data: learn() may improve it (045c)
        self.assertEqual((best["predicted"]["tg"], best["predicted"]["pp"], best["predicted"]["basis"]),
                         (round(mb["tg"], 2), round(mb["pp"], 1), "measured-best"))
        self.assertEqual(best["predicted"]["measured"]["tg_4k"], mb["tg_4k"])
        # reference and ablation are the ones planned without the override (prod/tiered; the physics best's spec ablation)
        self.assertEqual([c["label"] for c in py["candidates"]], ["prod/tiered", f"{self.fn_mb_img}/measured-best", "upstream/tiered+mtp"])
        self.assertEqual(py["candidates"][2]["role"], "ablation:spec")
        print(f"\nflash-next measured-best parity: {n} plan comparisons; best {best['label']} "
              f"tg {best['predicted']['tg']} pp {best['predicted']['pp']}")

    def test_ssd_tier_variant_shape_for_flash_next_iq3(self):
        if not os.path.exists(os.path.join(MODELS_ROOT, FNIQ3)):
            self.skipTest("Flash-Next IQ3_XXS not on disk")
        hname, hwf, hw = self.hws[0]
        py, _ = self.plan_pair(FNIQ3, None, True, hwf, hw)
        best = next(v for v in py["variants"] if v["label"] == "ae-llama-ssd/ssd-tier+mtp")
        self.assertEqual(py["candidates"][0]["label"], "prod/tiered")
        want = {"image": "ae-llama-ssd", "devices": [0, 1], "split_mode": "layer", "tensor_split": [83, 15], "n_cpu_moe": 0,
                "ctx": 32768, "ubatch": 1024, "batch": 1024, "fa": True, "kv_type": "f16", "kv_offload": True, "threads": 16,
                "no_warmup": True, "mem_limit_gb": 31, "tiered_by": "inferssd-sink"}
        self.assertEqual({k: best[k] for k in want}, want)
        self.assertEqual({k: best["spec"][k] for k in ("type", "model", "n_max")}, {"type": "draft-mtp", "model": FN_MTP, "n_max": 2})
        # learned tier budgets (ssd_tier_free_mib for the image ref) may be present; they are data, not shape
        ea = list(best["extra_args"])
        for flag in ("--ssd-vram-budget", "--ssd-vram-budget-pinned"):
            if flag in ea:
                i = ea.index(flag)
                del ea[i:i + 2]
        self.assertEqual(ea, ["--ssd-expert-source", "{ssd_alias_tsv}", "--fit", "off", "--defer-experts",
                                              "--no-repack", "--cache-ram", "0", "--ssd-host-headroom-mib", "22528",
                                              "--ssd-host-budget-mib", "20000", "--spec-draft-device", "SYCL0"])
        self.assertEqual({k: best["env"][k] for k in ("AE_VERIFY_MAX", "AE_MTP_EXPERTS", "AE_VERIFY_MODE")},
                         {"AE_VERIFY_MAX": "4", "AE_MTP_EXPERTS": "auto", "AE_VERIFY_MODE": "union"})
        pr = best["predicted"]
        self.assertEqual(pr["cls"], "moe-ssd-tiered")
        self.assertEqual(pr["eff"]["tg_basis"], "same model")
        self.assertAlmostEqual(pr["tg"], 13.96, delta=0.05)              # 025d: 13.96 t/s @4K with the head on
        self.assertAlmostEqual(pr["pp"], 50.3, delta=0.5)
        print(f"\nssd-tier variant: {best['label']} tg {pr['tg']} pp {pr['pp']}")

    def test_ssd_tier_rule_variants_match(self):
        if not os.path.exists(os.path.join(MODELS_ROOT, FNIQ3)):
            self.skipTest("Flash-Next IQ3_XXS not on disk")
        from ae.planner import tier_key

        def learned_ref(d):                  # the image tag the tier budgets were learned on (025c/025d)
            d["images"]["ae-llama-ssd"]["ref"] = "autoengine-llama:877f31c-vbatch"

        def by_model(d):
            from ae.store import model_key
            d["facts"]["ssd_tier_ts_by_model"] = {"value": {model_key(FNIQ3): [80, 18]}}

        def no_lever(d):
            d["levers"] = [l for l in d["levers"] if l.get("lever") != "layout:ssd-tier"]

        def no_feature(d):
            d["images"]["ae-llama-ssd"]["features"]["ssd_tier"] = False

        hname, hwf, hw = self.hws[0]
        seen = {}
        for name, edit in (("learned-ref", learned_ref), ("ts-by-model", by_model), ("no-lever", no_lever),
                           ("no-feature", no_feature)):
            rules, rf = self._ssd_rules_file(name, edit)
            for ctx in (None, 131072):
                py, rs = self.plan_pair(FNIQ3, ctx, False, hwf, hw, rules, rf)
                self.assertEqual(diffs(py, rs), [], (name, ctx))
            seen[name] = py
        ssd = lambda p: [v for v in p["variants"] if v.get("tiered_by")]
        v = ssd(seen["learned-ref"])[0]
        ref = "autoengine-llama:877f31c-vbatch"
        f = self.rules.fact("ssd_tier_free_mib")[tier_key(FNIQ3, ref, v)]
        m = load_profile(os.path.join(MODELS_ROOT, FNIQ3))
        comp = max([b["compute_mib_max"] for b in self.rules.data.get("buffers", []) if b.get("geom") == m.geometry], default=0)
        b0 = (f["dev0"] - max(1536, int(comp) + 512)) << 20
        i = v["extra_args"].index("--ssd-vram-budget")
        self.assertEqual(v["extra_args"][i:i + 4], ["--ssd-vram-budget", str(b0), "--ssd-vram-budget-pinned",
                                                    str((f["dev1"] - 1536) << 20)])
        self.assertEqual(v["extra_args"][-2:], ["--spec-draft-device", "SYCL0"])
        self.assertEqual(ssd(seen["ts-by-model"])[0]["tensor_split"], [80, 18])
        # (at 131072, above the measured ctx, the r5 item 1 sanity rank marks the far-too-fast physics variants instead)
        self.assertFalse(any((x["predicted"].get("ranked_below") or {}).get("lever") == "layout:ssd-tier"
                             for x in seen["no-lever"]["variants"]))
        self.assertEqual(ssd(seen["no-feature"]), [])

    def test_draft_ubatch_rule_matches_and_lowers_the_draft_card(self):
        """council r5 item 3: facts.draft_ubatch_by_model (a fixture value; rules.json carries none) puts draft_ubatch on
        every variant with a separate-file draft and lowers the draft card's compute term; Python and Rust agree, and the
        plan without the fact (the shipped rules) has no draft_ubatch anywhere."""
        if not os.path.exists(os.path.join(MODELS_ROOT, FNIQ3)):
            self.skipTest("Flash-Next IQ3_XXS not on disk")
        from ae.store import model_key
        self.assertNotIn("draft_ubatch_by_model", self.rules.facts)          # the ship gate is not met: no model turned on
        rules, rf = self._ssd_rules_file("draft-ub", lambda d: d["facts"].update(
            draft_ubatch_by_model={"value": {model_key(FNIQ3): 256}, "src": "test fixture"},
            draft_compute_mib_per_ubatch_token={"value": 1.31, "src": "test fixture"}))
        hname, hwf, hw = self.hws[0]
        for ctx in (None, 131072):
            base_py, base_rs = self.plan_pair(FNIQ3, ctx, False, hwf, hw)
            self.assertEqual(diffs(base_py, base_rs), [], ctx)
            self.assertFalse(any("draft_ubatch" in v for v in base_py["variants"]), ctx)
            py, rs = self.plan_pair(FNIQ3, ctx, False, hwf, hw, rules, rf)
            self.assertEqual(diffs(py, rs), [], ctx)
            by_label = {v["label"]: v for v in base_py["variants"]}
            with_head = [v for v in py["variants"] if (v.get("spec") or {}).get("model")]
            self.assertTrue(with_head, ctx)
            for v in py["variants"]:
                has_head = bool((v.get("spec") or {}).get("model"))
                self.assertEqual(v.get("draft_ubatch"), 256 if has_head else None, v["label"])
            lowered = 0
            for v in with_head:
                b = by_label.get(v["label"])
                if b is None or (b["tensor_split"], b["n_cpu_moe"]) != (v["tensor_split"], v["n_cpu_moe"]):
                    continue                   # a tiered layout is solved again with the room freed: other split, other fit
                g0, g1 = v["predicted"]["per_gpu_gib"], b["predicted"]["per_gpu_gib"]
                self.assertTrue(all(x <= y for x, y in zip(g0, g1)), (v["label"], g0, g1))      # never above the plain plan
                lowered += any(x < y for x, y in zip(g0, g1))
            self.assertGreater(lowered, 0, ctx)
            for v in py["variants"]:                         # variants without a head are byte-identical to the plain plan
                if not (v.get("spec") or {}).get("model") and v["label"] in by_label:
                    self.assertEqual(v, by_label[v["label"]], v["label"])

    def test_ssd_tier_head_off_without_attached_head(self):
        """Fake models tree with the IQ3_XXS shards but no MTP head file: the ssd-tier variant runs head-off."""
        import ae.cli, ae.planner
        src = os.path.join(MODELS_ROOT, FNIQ3)
        if not os.path.exists(src):
            self.skipTest("Flash-Next IQ3_XXS not on disk")
        root = os.path.join(self.tmp, "models-root-ssd")
        g = "models/fn/" + os.path.basename(FNIQ3)
        os.makedirs(os.path.join(root, "models", "fn"))
        for f in glob.glob(os.path.join(os.path.dirname(src), "*-of-*.gguf")):
            os.symlink(f, os.path.join(root, "models", "fn", os.path.basename(f)))
        old = ae.planner.MODELS_ROOT, ae.cli.MODELS_ROOT
        ae.planner.MODELS_ROOT = ae.cli.MODELS_ROOT = root
        try:
            hname, hwf, hw = self.hws[0]
            py = json.loads(json.dumps(do_plan(g, None, False, self.rules, hw), default=str))
            rs = json.loads(run_rs("plan", g, "--hw", hwf, "--no-reference", env={"AE_MODELS_ROOT": root}).stdout)
        finally:
            ae.planner.MODELS_ROOT, ae.cli.MODELS_ROOT = old
        self.assertEqual(diffs(py, rs), [])
        (v,) = [v for v in py["variants"] if v.get("tiered_by")]
        self.assertEqual(v["label"], "ae-llama-ssd/ssd-tier")
        self.assertIsNone(v["spec"])
        self.assertNotIn("--spec-draft-device", v["extra_args"])

    def test_27b_best_stays_tensor_mtp(self):
        """041a (tensor + built-in MTP n=2) is both the measured best and the physics best: one candidate, measured."""
        if not os.path.exists(os.path.join(MODELS_ROOT, Q27V31)):
            self.skipTest("27B v31 not on disk")
        hname, hwf, hw = self.hws[0]
        py, rs = self.plan_pair(Q27V31, None, True, hwf, hw)
        self.assertEqual(diffs(py, rs), [])
        best = next(c for c in py["candidates"] if c["role"] == "best-predicted")
        from ae.store import model_key
        mb_img = self.rules.data["measured_best"][model_key(Q27V31)]["config"]["image"]   # live: learn() moves it
        self.assertEqual(best["label"], f"{mb_img}/measured-best")
        self.assertEqual((best["split_mode"], best["spec"]), ("tensor", {"type": "draft-mtp", "n_max": 2}))
        self.assertEqual(best["env"].get("SYCL_ENABLE_DEFAULT_CONTEXTS"), "0")
        mb = self.rules.data["measured_best"][model_key(Q27V31)]["measured"]     # live-20261114 freeze: 048c
        self.assertEqual((best["predicted"]["tg"], best["predicted"]["pp"]), (round(mb["tg"], 2), round(mb["pp"], 1)))
        self.assertEqual(best["env"].get("GGML_SYCL_IQ4NL_NCOLS"), "1")
        self.assertNotIn("GGML_SYCL_B50LINK", best["env"])
        self.assertFalse(any(v.get("tiered_by") or v["image"] == "ae-llama-ssd" for v in py["variants"]))
        bare = self._bare_rules()
        py0, rs0 = self.plan_pair(Q27V31, None, True, hwf, hw, bare[0], bare[1])
        self.assertEqual(diffs(py0, rs0), [])
        best0 = next(c for c in py0["candidates"] if c["role"] == "best-predicted")
        # physics best: tensor + built-in MTP; since trimts (0616) an image that can trim the head under tensor split
        # predicts the trim gain and wins, with the trim env set
        phys = best0["image"]
        self.assertEqual(best0["label"], f"{phys}/tensor+mtp")
        if phys != "ae-llama":
            self.assertTrue(self.rules.images[phys]["features"].get("mtp_trim_tensor"), phys)
            self.assertEqual(best0["env"].get("LLAMA_MTP_DRAFT_VOCAB"), "98304")
        strip = lambda c: {k: v for k, v in c.items() if k not in ("label", "predicted", "role")}   # noqa: E731
        # the freeze (and later learned bests) moved the measured best to another image + env flags: the same shape
        # as the physics best, only image and env differ, so it is a distinct config and no enumerated variant is dropped
        shape = lambda c: {k: v for k, v in strip(c).items()                                  # noqa: E731
                           if k not in ("image", "env") and not (k == "extra_args" and not v)}
        self.assertEqual(shape(best0), shape(best))
        self.assertEqual(best["image"], mb_img)
        self.assertEqual(len(py["variants"]), len(py0["variants"]) + 1)
        # reference unchanged; the spec ablation follows the measured best onto its image
        self.assertEqual(py["candidates"][0]["label"], py0["candidates"][0]["label"])
        self.assertEqual([c["label"] for c in py["candidates"]][2:], [c["label"].replace(f"{phys}/", f"{mb_img}/")
                                                                       for c in py0["candidates"]][2:])

    # ---- rules.measured_best (measured beats predicted)
    def _bare_rules(self):
        data = copy.deepcopy(self.rules.data)
        data.pop("measured_best", None)
        rf = os.path.join(self.tmp, "rules-no-measured-best.json")
        with open(rf, "w") as fh:
            json.dump(data, fh)
        return Rules(data), rf

    def test_measured_best_changes_only_its_models(self):
        """Every model on disk plans exactly as without rules.measured_best, except the two Phase 1 models seeded from
        043a/041a; and the Rust planner agrees on the plans without the table."""
        models = disk_models()
        rules0, rf0 = self._bare_rules()
        hname, hwf, hw = self.hws[0]
        changed, n = set(), 0
        for g in models:
            for use_ref in (True, False):
                py, _ = self.plan_pair(g, None, use_ref, hwf, hw, None, None)
                py0, rs0 = self.plan_pair(g, None, use_ref, hwf, hw, rules0, rf0)
                self.assertEqual(diffs(py0, rs0), [], (g, use_ref))
                n += 1
                if diffs(py, py0):
                    changed.add(g)
        on_disk = {g for g in (FNIQ3, Q27V31) if os.path.exists(os.path.join(MODELS_ROOT, g))}
        self.assertEqual(changed, on_disk)
        print(f"\nmeasured-best scope: {n} plan pairs over {len(models)} models; changed {sorted(changed)}")

    def test_measured_best_rule_variants_match(self):
        """Override edge cases, Python vs Rust: image unavailable / disabled, requested ctx above the measured one, a
        foreign gguf in the entry, a malformed entry, and an entry whose config is the reference's."""
        from ae import planner, rust_plan
        from ae.store import model_key
        if not os.path.exists(os.path.join(MODELS_ROOT, FNIQ3)):
            self.skipTest("Flash-Next IQ3_XXS not on disk")
        hname, hwf, hw = self.hws[0]
        m = load_profile(os.path.join(MODELS_ROOT, FNIQ3))
        key = model_key(FNIQ3)

        def edited(edit):
            data = copy.deepcopy(self.rules.data)
            edit(data["measured_best"][key], data)
            return Rules(data)

        def disabled(e, d):
            d["images"][e["config"]["image"]]["disabled"] = True

        def foreign(e, d):
            e["config"]["gguf"] = Q27V31

        def malformed(e, d):
            e["measured"] = {"tg": "fast"}

        def as_reference(e, d):
            ref = planner.plan(m, hw, FNIQ3, Rules({k: v for k, v in d.items() if k != "measured_best"}))["candidates"][0]
            e["config"] = {k: v for k, v in ref.items() if k not in ("label", "predicted", "role")}

        cases = [("as-is", self.rules, {}, True), ("images", self.rules, {"available_images": ["prod", "upstream"]}, False),
                 ("images-by-ref", self.rules, {"available_images": [self.rules.images[self.fn_mb_img]["ref"]]}, True),
                 ("ctx-above", self.rules, {"ctx": 65536}, True), ("ctx-below", self.rules, {"ctx": 16384}, True),
                 ("ctx-above-unavailable", self.rules, {"ctx": 65536, "available_images": ["prod", "upstream"]}, False),
                 ("disabled", edited(disabled), {}, False), ("foreign-gguf", edited(foreign), {}, False),
                 ("malformed", edited(malformed), {}, False), ("as-reference", edited(as_reference), {}, True),
                 ("budget-2", self.rules, {"budget": 2}, True)]
        for name, rules, kw, present in cases:
            py = json.loads(json.dumps(planner.plan(m, hw, FNIQ3, rules, **kw), default=str))
            rs = rust_plan.plan(m, hw, FNIQ3, rules, **kw)
            self.assertEqual(diffs(py, rs), [], name)
            self.assertEqual("/measured-best" in py["variants"][0]["label"], present, name)
            if present:
                best = next(c for c in py["candidates"] if c["role"] == "best-predicted")
                self.assertEqual(best["label"], py["variants"][0]["label"], name)
                self.assertFalse(py["candidates"][0]["label"].endswith("/measured-best"), name)
                self.assertEqual(sum("/measured-best" in v["label"] for v in py["variants"]), 1, name)

    # ---- measured-best above its measured ctx (council r5 item 1)
    def _plan_both(self, g, ctx, rules=None, **kw):
        from ae import planner, rust_plan
        hname, hwf, hw = self.hws[0]
        m = load_profile(os.path.join(MODELS_ROOT, g))
        rules = rules or self.rules
        py = json.loads(json.dumps(planner.plan(m, hw, g, rules, ctx=ctx, **kw), default=str))
        rs = rust_plan.plan(m, hw, g, rules, ctx=ctx, **kw)
        self.assertEqual(diffs(py, rs), [], (g, ctx, kw))
        return py

    def test_measured_best_kept_above_measured_ctx(self):
        """Golden, on the real headers: above the measured 32,768 the measured config is kept at the requested ctx
        (27B at 32,769 / 65,536 / 131,072 / 135,168 through the physics fit, with the iq4ro env; Flash-Next at 65,536
        through the fit, at 131,072 / 135,168 through the 0513 measured_fit row), labelled measured-best@32768 with the
        measured numbers; Flash-Next never names upstream/tiered as best at 65,536, also when the measured image is gone."""
        from ae.store import model_key
        for g in (Q27V31, FNIQ3):
            if not os.path.exists(os.path.join(MODELS_ROOT, g)):
                self.skipTest(f"{g} not on disk")
        cases = [(Q27V31, c, "physics") for c in (32769, 65536, 131072, 135168)] + \
                [(FNIQ3, c, "physics") for c in (65536, 131072, 135168)]   # 0621 layout fits by physics at 128K (GPU1 +5 GiB)
        for g, ctx, basis in cases:
            e = self.rules.data["measured_best"][model_key(g)]
            py = self._plan_both(g, ctx)
            best = next(c for c in py["candidates"] if c["role"] == "best-predicted")
            img = e["config"]["image"]
            self.assertEqual((py["variants"][0]["label"], best["label"]), (f"{img}/measured-best@32768",) * 2, (g, ctx))
            want = {k: v for k, v in e["config"].items() if k != "ctx"}
            self.assertEqual({k: best[k] for k in want}, want, (g, ctx))
            p = best["predicted"]
            self.assertEqual((best["ctx"], p["fit_basis"], p["measured_ctx"], p["fit"], p["tg"], p["pp"], p["basis"]),
                             (ctx, basis, 32768, True, round(e["measured"]["tg"], 2), round(e["measured"]["pp"], 1),
                              "measured-best"), (g, ctx))
            self.assertEqual(p["physics"]["fit"], basis == "physics", (g, ctx))
            if g == Q27V31:
                self.assertEqual(best["env"].get("GGML_SYCL_IQ4_REORDER"), "1")
            # physics predictions far above the measured tg rank below the rest
            for v in py["variants"][1:]:
                self.assertEqual(bool(v["predicted"].get("ranked_below")),
                                 v["predicted"]["tg"] > 1.5 * e["measured"]["tg"] or v["predicted"].get("ranked_below", {}).get("lever") == "layout:ssd-tier",
                                 (g, ctx, v["label"]))
        for kw in ({}, {"available_images": ["prod", "upstream", "combo", "ae-llama", "ae-llama-ssd"]}):
            py = self._plan_both(FNIQ3, 65536, **kw)
            best = next(c for c in py["candidates"] if c["role"] == "best-predicted")
            self.assertNotEqual(best["label"], "upstream/tiered", kw)
            # the fallback is a physics pick the measurement makes plausible (tg <= 1.5x the measured 18.1)
            self.assertLessEqual(best["predicted"]["tg"], 1.5 * self.rules.data["measured_best"][IQ3_KEY]["measured"]["tg"], kw)
        print(f"\nmeasured-best above 32K: {len(cases)} golden plans; Flash-Next @65536 without the image: {best['label']}")

    def test_measured_best_dropped_without_fit(self):
        """A config the physics fit rejects at the requested ctx is planned only on a matching measured_fit row: no rows,
        a row of another layout, a row measured below the requested ctx, a failed row or another model's row all give
        no measured-best (Flash-Next fits at 32K but not at 128K); a row of the same layout on another image matches."""
        from ae.store import model_key
        if not os.path.exists(os.path.join(MODELS_ROOT, FNIQ3)):
            self.skipTest("Flash-Next IQ3_XXS not on disk")
        key = model_key(FNIQ3)

        def edited(edit):
            data = copy.deepcopy(self.rules.data)
            # the 0513 row's layout (26,22, draft on SYCL1), which physics rejects at 128K; the 0621 layout fits by physics
            data["measured_best"][key]["config"].update(tensor_split=[26, 22])
            data["measured_best"][key]["config"].pop("extra_args", None)
            data["measured_fit"] = [r for r in data["measured_fit"] if r["model"] == key]
            self.assertEqual(len(data["measured_fit"]), 1)
            edit(data["measured_fit"][0], data)
            return Rules(data)

        def none(r, d):
            d.pop("measured_fit")

        cases = [("no-rows", none, False), ("other-ubatch", lambda r, d: r["config"].update(ubatch=2048), False),
                 ("other-ncm", lambda r, d: r["config"].update(n_cpu_moe=40), False),
                 ("row-ctx-below", lambda r, d: r["config"].update(ctx=131071), False),
                 ("not-ok", lambda r, d: r.update(ok=False), False), ("other-model", lambda r, d: r.update(model="x"), False),
                 ("other-gguf", lambda r, d: r["config"].update(gguf=Q27V31), False),
                 ("other-image-env", lambda r, d: r["config"].update(image="ae-llama-master", env={"GGML_SYCL_TOP_K_MASK": "1"}), True),
                 ("as-is", lambda r, d: None, True)]
        for name, edit, present in cases:
            rules = edited(edit)
            py = self._plan_both(FNIQ3, 131072, rules)
            self.assertEqual(any("/measured-best" in v["label"] for v in py["variants"]), present, name)
            best = next(c for c in py["candidates"] if c["role"] == "best-predicted")
            self.assertNotEqual(best["label"], "upstream/tiered", name)
            self.assertLessEqual(best["predicted"]["tg"], 1.5 * self.rules.data["measured_best"][IQ3_KEY]["measured"]["tg"], name)
            # at 65536 the physics fit passes: rows do not matter; at <= 32768 nothing changes
            py = self._plan_both(FNIQ3, 65536, rules)
            self.assertEqual(py["variants"][0]["predicted"].get("fit_basis"), "physics", name)
            py = self._plan_both(FNIQ3, 32768, rules)
            self.assertEqual(py["variants"][0]["label"], f"{self.fn_mb_img}/measured-best", name)
            self.assertNotIn("fit_basis", py["variants"][0]["predicted"], name)

    @unittest.skip("expected lag (manager li97, 2026-11-15): state/live/frozen.json is the production-owned launch config "
                   "and stays as it is until the owner orders a cutover; rules.json/master carry the newer measured defaults. "
                   "Re-enable this test when frozen.json is updated.")
    def test_plan_argv_at_live_ctx_matches_frozen(self):
        """At the live contexts (frozen.json -c) the planned best's server flags equal frozen.json's, except the
        image, the ctx and the harness's own --host/--port; --cache-ram / --ctx-checkpoints (r4 item 4: plan-owned)
        and env differences are printed, not failed."""
        from ae.launch import server_args
        fz = jload(os.path.join(ROOT, "state", "live", "frozen.json"))
        gaps = []

        def drop(a, names):
            out, i = [], 0
            while i < len(a):
                if a[i] in names:
                    i += 2
                    continue
                out.append(a[i])
                i += 1
            return out
        for name, e in sorted(fz["models"].items()):
            if not os.path.exists(os.path.join(MODELS_ROOT, e["gguf"])):
                self.skipTest(f"{e['gguf']} not on disk")
            fl = [str(x) for x in e["flags"]]
            ctx = int(fl[fl.index("-c") + 1])
            self.assertGreater(ctx, 32768, name)
            py = self._plan_both(e["gguf"], ctx)
            best = next(c for c in py["candidates"] if c["role"] == "best-predicted")
            self.assertIn("/measured-best@", best["label"], name)
            a = server_args(best)
            a = a[a.index("-m") + 2:]                    # frozen flags start after the model path
            host = ("--cache-ram", "-cram", "--ctx-checkpoints", "-ctxcp")
            self.assertEqual(drop(a, ("--host", "--port") + host), drop(fl, host), name)
            hp, hf = [x for x in a if x in host], [x for x in fl if x in host]
            if hp != hf or [a[a.index(x) + 1] for x in hp] != [fl[fl.index(x) + 1] for x in hf]:
                gaps.append(f"{name}: host cache plan {[(x, a[a.index(x) + 1]) for x in hp]} frozen {[(x, fl[fl.index(x) + 1]) for x in hf]}")
            env_p, env_f = best.get("env") or {}, e.get("env") or {}
            for k in sorted(set(env_p) | set(env_f)):
                if env_p.get(k) != env_f.get(k):
                    gaps.append(f"{name}: env {k} plan {env_p.get(k)!r} frozen {env_f.get(k)!r}")
            if (best.get("mem_limit_gb") or None) != (e.get("memory_gb") or None):
                gaps.append(f"{name}: memory plan {best.get('mem_limit_gb')} frozen {e.get('memory_gb')}")
            gaps.append(f"{name}: image plan {best['image']} frozen {fz.get('image')} (ctx {ctx})")
        print("\nplan vs frozen.json gaps:\n  " + "\n  ".join(gaps))

    def test_iter_model_config_from_planned_ssd_tier(self):
        """ae iter-plan --layout ssd-tier: the planned 025d config with the step's image, learned budgets, alias TSV."""
        if not os.path.exists(os.path.join(MODELS_ROOT, FNIQ3)):
            self.skipTest("Flash-Next IQ3_XXS not on disk")
        from ae import iterate
        from ae.store import model_key
        eng = {"ae-llama-vbatch5": {"ref": "autoengine-llama:877f31c-vbatch", "tool": "/app/llama-server"}}
        out = os.path.join(self.tmp, "ae-root")
        old = iterate.AE
        iterate.AE = out
        try:
            cfg = iterate.model_config(FNIQ3, "ae-llama-vbatch5", eng, self.rules, self.hw, layout="ssd-tier")
        finally:
            iterate.AE = old
        idx = os.path.join(out, "state", "ssd", model_key(FNIQ3))
        self.assertTrue(os.path.getsize(os.path.join(idx, "experts.tsv")) > 0)
        self.assertEqual(cfg["mounts"], [f"{idx}:/ae/ssd:ro"])
        budget = iterate.tier_budget_args(self.rules, FNIQ3, "autoengine-llama:877f31c-vbatch", cfg)
        self.assertEqual(len(budget), 4)
        self.assertEqual(cfg["extra_args"], ["--ssd-expert-source", '["/ae/ssd/experts.tsv"]', "--fit", "off", "--defer-experts",
                                             "--no-repack", "--cache-ram", "0", "--ssd-host-headroom-mib", "22528",
                                             "--ssd-host-budget-mib", "20000"] + budget + ["--spec-draft-device", "SYCL0"])
        self.assertEqual((cfg["image"], cfg["tiered_by"], cfg["n_cpu_moe"], cfg["tensor_split"], cfg["spec"]["model"]),
                         ("ae-llama-vbatch5", "inferssd-sink", 0, [83, 15], FN_MTP))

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
        n = n_ref_default = 0
        for g in ("models/Qwen3.5-9B-UD-Q4_K_XL/Qwen3.5-9B-UD-Q4_K_XL.gguf", "models/qwen36/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
                  "candidates/hf-downloads/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf",
                  "candidates/hf-downloads/qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf",
                  "candidates/hf-downloads/qwen3.8-flash-next-q4/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"):
            if not os.path.exists(os.path.join(MODELS_ROOT, g)):
                continue
            m = load_profile(os.path.join(MODELS_ROOT, g))
            ref = ref_for(self.rules, m, g)
            # {"reference": ref} without ctx: planner.plan uses ctx_default, not the reference's ctx
            for kw in ({}, {"ctx": 16384}, {"reference": ref, "ctx": (ref or {}).get("ctx")}, {"reference": ref},
                       {"reference": dict(ref or {}, ctx=16384)}, {"available_images": ["combo", "prod"]}, {"budget": 2}):
                if "reference" in kw and ref is None:
                    continue
                py = json.loads(json.dumps(planner.plan(m, hw, g, self.rules, **kw), default=str))
                rs = rust_plan.plan(m, hw, g, self.rules, **kw)
                self.assertEqual(diffs(py, rs), [], (g, kw.keys()))
                if "reference" in kw and "ctx" not in kw:
                    self.assertEqual(rs["ctx"], self.rules.fact("ctx_default", 32768), g)
                    n_ref_default += kw["reference"].get("ctx") != rs["ctx"]
                n += 1
            best = py["candidates"][-1]
            cfg = {k: v for k, v in best.items() if k not in ("label", "predicted", "role")}
            self.assertEqual(diffs(planner.predict(m, hw, cfg, self.rules), rust_plan.predict(m, hw, cfg, self.rules)), [], g)
            self.assertEqual(diffs(json.loads(json.dumps(do_plan(g, None, True, self.rules, hw), default=str)),
                                   rust_plan.do_plan(g, None, True, self.rules, hw)), [], g)
        self.assertGreater(n, 8)
        self.assertGreater(n_ref_default, 0, "no shim case had a reference ctx different from ctx_default")

    def test_shim_rel_and_reference_without_ctx(self):
        from ae import rust_plan
        self.assertEqual(rust_plan._rel(MODELS_ROOT + "/models/a/x.gguf"), "models/a/x.gguf")
        self.assertEqual(rust_plan._rel(MODELS_ROOT + "2/x.gguf"), MODELS_ROOT + "2/x.gguf")
        self.assertEqual(rust_plan._rel("models/a/x.gguf"), "models/a/x.gguf")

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
