"""AE-1 config checker tests (stdlib unittest; run: python3 -m unittest tests.test_ae1_config)."""
import contextlib
import copy
import importlib.util
import io
import json
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKER = os.path.join(ROOT, "engine", "check-ae1-config.py")
_spec = importlib.util.spec_from_file_location("check_ae1_config", CHECKER)
ck = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ck)

with open(os.path.join(ROOT, "engine", "LLAMA_PIN.json")) as _f:
    PIN = json.load(_f)
with open(os.path.join(ROOT, "engine", "config", "models.ini")) as _f:
    INI = _f.read()

# Synthetic fixture: neutral names only (model-a, model-b, ...).
BASE = """version = 1
[*]
threads = 16

[model-a]
# ae.slot = retrieval
# ae.lane = cpu
# ae.residency = resident
model = /models/a.gguf
device = none
n-gpu-layers = 0
mmproj = /models/a-proj.gguf
mmproj-device = none

[model-b]
# ae.slot = code_rag
# ae.lane = gpu0
# ae.residency = resident
# ae.vram-mib = 12000
# ae.vram-source = test
# ae.forbid-env = SOME_TRIM_VAR
model = /models/b.gguf
ctx-size = 51200
n-gpu-layers = 99
split-mode = none
main-gpu = 0
cache-type-k = f16
cache-type-v = f16

[model-c]
# ae.lane = auto
model = /models/c.gguf
"""


def run_ini(text, pin=PIN):
    rep = ck.Report()
    ck.check_ini(text, pin, rep)
    return rep


def run_pin(pin):
    rep = ck.Report()
    ck.check_pin(pin, ROOT, rep)
    return rep


class RealFiles(unittest.TestCase):
    def test_committed_pin_and_ini_pass(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = ck.main(["-q"])
        self.assertEqual(rc, 0, out.getvalue())
        self.assertIn("PASS:", out.getvalue())

    def test_committed_retrieval_is_cpu_and_code_rag_f16(self):
        _, secs = ck.parse_ini(INI, ck.Report())
        by_slot = {s["ann"].get("slot"): s for s in secs if s["ann"].get("slot")}
        self.assertEqual(by_slot["retrieval"]["ann"]["lane"], "cpu")
        self.assertEqual(ck.val(by_slot["retrieval"], "device"), "none")
        self.assertEqual(ck.val(by_slot["code_rag"], "cache-type-k"), "f16")
        self.assertEqual(ck.val(by_slot["code_rag"], "cache-type-v"), "f16")
        kv = [ck.val(s, k) for s in secs for k in ck.CACHE_KEYS if ck.val(s, k)]
        self.assertTrue(kv)
        self.assertFalse([v for v in kv if v.lower().startswith("q4")])


class Fixture(unittest.TestCase):
    def assertFails(self, text, pattern, pin=PIN):
        rep = run_ini(text, pin)
        self.assertTrue(any(re.search(pattern, f) for f in rep.fail), f"no failure matching {pattern!r}: {rep.fail}")

    def test_base_passes(self):
        self.assertEqual(run_ini(BASE).fail, [])

    def test_retrieval_on_gpu_fails(self):
        self.assertFails(BASE.replace("device = none\nn-gpu-layers = 0\n", "n-gpu-layers = 999\n", 1), r"cpu lane sets")
        self.assertFails(BASE.replace("# ae.lane = cpu", "# ae.lane = gpu1", 1), r"retrieval may run on \['cpu'\]")

    def test_retrieval_projector_on_gpu_fails(self):
        self.assertFails(BASE.replace("mmproj-device = none\n", ""), r"projector on the CPU")

    def test_q4_kv_fails(self):
        self.assertFails(BASE.replace("cache-type-k = f16", "cache-type-k = q4_0"), r"waiver")

    def test_code_rag_needs_explicit_f16(self):
        self.assertFails(BASE.replace("cache-type-v = f16\n", ""), r"code_rag cache-type-v = f16")
        self.assertFails(BASE.replace("cache-type-v = f16", "cache-type-v = q8_0"), r"code_rag cache-type-v = f16")

    def test_duplicate_section_fails(self):
        self.assertFails(BASE + "\n[model-c]\n# ae.lane = auto\nmodel = /x.gguf\n", r"duplicate section \[model-c\]")

    def test_alias_duplicate_key_fails(self):
        self.assertFails(BASE.replace("n-gpu-layers = 99", "n-gpu-layers = 99\nngl = 999"), r"duplicate key ngl")

    def test_bad_syntax_fails(self):
        self.assertFails(BASE.replace("threads = 16", "threads 16"), r"not 'key = value'")

    def test_vram_over_cap_fails(self):
        self.assertFails(BASE.replace("ae.vram-mib = 12000", "ae.vram-mib = 15500"), r"12000|15500 MiB < 15500")

    def test_resident_pair_over_cap_fails(self):
        extra = ("\n[model-d]\n# ae.slot = fast_worker\n# ae.lane = gpu0\n# ae.residency = resident\n# ae.vram-mib = 4000\n"
                 "# ae.vram-source = test\nmodel = /d.gguf\nn-gpu-layers = 99\nsplit-mode = none\nmain-gpu = 0\n")
        self.assertFails(BASE + extra, r"resident on gpu0")

    def test_slot_gpu_preset_needs_measurement(self):
        self.assertFails(BASE.replace("# ae.vram-mib = 12000\n", ""), r"needs a measured")

    def test_wrong_main_gpu_fails(self):
        self.assertFails(BASE.replace("main-gpu = 0", "main-gpu = 1"), r"main-gpu = 0")

    def test_forbidden_env_fails(self):
        self.assertFails(BASE.replace("cache-type-k = f16", "cache-type-k = f16\nenv.SOME_TRIM_VAR = 1"), r"forbidden env")

    def test_slot_bound_twice_fails(self):
        self.assertFails(BASE.replace("[model-c]\n# ae.lane = auto", "[model-c]\n# ae.slot = code_rag\n# ae.lane = gpu1"),
                         r"bound once")

    def test_unknown_slot_and_lane_fail(self):
        self.assertFails(BASE.replace("# ae.slot = code_rag", "# ae.slot = vision"), r"one of the 9 slots")
        self.assertFails(BASE.replace("# ae.lane = auto", "# ae.lane = gpu2"), r"ae.lane in")

    def test_auto_lane_fit_off_fails(self):
        self.assertFails(BASE.replace("model = /models/c.gguf", "model = /models/c.gguf\nfit = off"), r"keeps --fit on")

    def test_auto_lane_small_fit_target_fails(self):
        self.assertFails(BASE.replace("model = /models/c.gguf", "model = /models/c.gguf\nfit-target = 256"), r"fit-target 256")

    def test_missing_required_slot_fails(self):
        self.assertFails(BASE.replace("# ae.slot = retrieval\n", ""), r"slot retrieval is bound")


class Pin(unittest.TestCase):
    def test_pin_passes(self):
        self.assertEqual(run_pin(PIN).fail, [])

    def mutated(self, fn):
        p = copy.deepcopy(PIN)
        fn(p)
        return run_pin(p).fail

    def test_short_commit_fails(self):
        self.assertTrue(self.mutated(lambda p: p.update(engineCommit="5f60181")))

    def test_cap_above_15500_fails(self):
        self.assertTrue(self.mutated(lambda p: p.update(vramCapMiB=16000)))

    def test_bad_sha_fails(self):
        self.assertTrue(self.mutated(lambda p: p["sha256"].update({"/app/llama-server": "abc"})))

    def test_missing_lane_fails(self):
        self.assertTrue(self.mutated(lambda p: p.update(lanes=[l for l in p["lanes"] if l["lane"] != "cpu"])))

    def test_duplicate_sycl_index_fails(self):
        def f(p):
            p["lanes"][1]["syclIndex"] = 0
        self.assertTrue(self.mutated(f))

    def test_executables_commit_must_match(self):
        self.assertTrue(self.mutated(lambda p: p["build"]["executables"].update(commit="0" * 40)))


class NoModelNames(unittest.TestCase):
    """Zero hardcoded model names in code (2026-12-03-9slot-autorouter.md 1.8 denylist)."""
    DENY = re.compile(r"qwen|gemma|bonsai|lfm|llama-?\d|mistral|phi-?\d|flash-next|inkling|deepseek-?(v|r)\d|gpt-\d|claude-|gemini-\d",
                      re.I)

    def test_checker_has_no_model_names(self):
        with open(CHECKER) as f:
            hits = [ln for ln in f.read().splitlines() if self.DENY.search(ln)]
        self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main()
