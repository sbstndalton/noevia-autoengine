"""AE-2 dual-B50 lane tests (stdlib unittest; run: python3 -m unittest tests/test_ae2_lanes.py).

Offline only: no docker (a fake binary records any call), no GPU, no network, no live file.
"""
import contextlib
import copy
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "engine")
SCRIPT = os.path.join(ENGINE, "autoengine-gate-and-promote.sh")


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ENGINE, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ck = _load("check_ae2_lanes", "check-ae2-lanes.py")
dv = _load("derive_lane_inis_t", "derive-lane-inis.py")
gl = _load("ae2_gate_lib", "ae2-gate-lib.py")

with open(os.path.join(ENGINE, "LLAMA_PIN.json")) as _f:
    PIN = json.load(_f)
with open(os.path.join(ENGINE, "compose.dual-b50.yaml")) as _f:
    COMPOSE_TEXT = _f.read()
COMPOSE = ck.parse_yaml(COMPOSE_TEXT)


def compose_fail(doc, pin=PIN, live_env=None):
    rep = ck.ae1.Report()
    ck.check_compose(doc, pin, rep, live_env)
    return rep.fail


def pin_fail(pin):
    rep = ck.ae1.Report()
    ck.check_pin(pin, ROOT, rep)
    return rep.fail


def read(path):
    with open(path) as f:
        return f.read()


def write(path, text, mode="w"):
    with open(path, mode) as f:
        f.write(text)


def any_match(msgs, pattern):
    return any(re.search(pattern, m) for m in msgs)


# ------------------------------------------------------------------ committed files

class RealFiles(unittest.TestCase):
    def test_committed_lanes_pass(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = ck.main(["-q"])
        self.assertEqual(rc, 0, out.getvalue())
        self.assertIn("PASS:", out.getvalue())

    def test_lane_inis_are_derived(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = dv.main(["--check"])
        self.assertEqual(rc, 0, out.getvalue())

    def test_ae1_check_still_passes_with_extended_pin(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = ck.ae1.main(["-q"])
        self.assertEqual(rc, 0, out.getvalue())

    def test_zero_q4_kv_in_lane_files(self):
        for ln in ("gpu0", "gpu1", "box", "cpu"):
            with open(os.path.join(ENGINE, "config", f"models.{ln}.ini")) as f:
                self.assertIsNone(ck.Q4_RAW.search(f.read()), ln)

    def test_code_rag_on_gpu0_f16_51200(self):
        secs = gl.Ctx(os.path.join(ENGINE, "LLAMA_PIN.json"), ROOT).ini_sections("gpu0")
        rag = [s for s in secs if s[1].get("slot") == "code_rag"]
        self.assertEqual(len(rag), 1)
        self.assertEqual((rag[0][2]["cache-type-k"], rag[0][2]["cache-type-v"], rag[0][2]["ctx-size"]), ("f16", "f16", "51200"))

    def test_retrieval_on_cpu_lane(self):
        secs = gl.Ctx(os.path.join(ENGINE, "LLAMA_PIN.json"), ROOT).ini_sections("cpu")
        ret = [s for s in secs if s[1].get("slot") == "retrieval"]
        self.assertEqual(len(ret), 1)
        k = ret[0][2]
        self.assertEqual((k["device"], k["n-gpu-layers"], k["mmproj-device"]), ("none", "0", "none"))

    def test_subset_parser_matches_pyyaml(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML not installed")

        def norm(x):
            if isinstance(x, dict):
                return {k: norm(v) for k, v in x.items()}
            if isinstance(x, list):
                return [norm(v) for v in x]
            return None if x is None else str(x)
        self.assertEqual(norm(yaml.safe_load(COMPOSE_TEXT)), norm(COMPOSE))


# ------------------------------------------------------------------ YAML subset parser

class Yaml(unittest.TestCase):
    def test_flow_quotes_comments(self):
        d = ck.parse_yaml('a:\n  b: [x, "y z", \'q\']  # c\n  c: "8080"\n  d: {}\n  e:\n    - k: v\n      j: w\n    - s\n')
        self.assertEqual(d, {"a": {"b": ["x", "y z", "q"], "c": "8080", "d": {}, "e": [{"k": "v", "j": "w"}, "s"]}})

    def test_unsupported_rejected(self):
        for bad in ("a: &x 1\n", "a: *x\n", "a:\n\tb: 1\n", "a: 1\na: 2\n", "a: [b, [c]]\n", "a: {b: 1}\n", "---\na: 1\n"):
            with self.assertRaises(ck.YamlError, msg=bad):
                ck.parse_yaml(bad)


# ------------------------------------------------------------------ compose

class Compose(unittest.TestCase):
    def mut(self, fn):
        d = copy.deepcopy(COMPOSE)
        fn(d["services"])
        return compose_fail(d)

    def test_committed_compose_passes(self):
        self.assertEqual(compose_fail(COMPOSE), [])

    def test_gpu0_sees_only_render128(self):
        extra = {"source": "/dev/dri/by-path/pci-0000:08:00.0-render", "target": "/dev/dri/renderD129", "permissions": "rwm"}
        self.assertTrue(any_match(self.mut(lambda s: s["llama-gpu0"]["devices"].append(extra)), r"llama-gpu0 render nodes"))

    def test_gpu1_swapped_to_render128_fails(self):
        def f(s):
            s["llama-gpu1"]["devices"][0]["target"] = "/dev/dri/renderD128"
        self.assertTrue(any_match(self.mut(f), r"llama-gpu1 render nodes"))

    def test_box_needs_both_cards(self):
        self.assertTrue(any_match(self.mut(lambda s: s["llama-box"]["devices"].pop()), r"llama-box render nodes"))

    def test_cpu_lane_has_no_device(self):
        dev = {"source": "/dev/dri/by-path/pci-0000:04:00.0-render", "target": "/dev/dri/renderD128"}
        self.assertTrue(any_match(self.mut(lambda s: s["llama-cpu"].update(devices=[dev])), r"llama-cpu has no devices"))

    def test_non_loopback_port_fails(self):
        def f(s):
            s["llama-gpu1"]["ports"] = ["0.0.0.0:${AE_GPU1_PORT:-18101}:8080"]
        self.assertTrue(any_match(self.mut(f), r"llama-gpu1 port bound to 127.0.0.1"))

    def test_port_default_must_match_pin(self):
        def f(s):
            s["llama-box"]["ports"] = ["127.0.0.1:${AE_BOX_PORT:-18199}:8080"]
        self.assertTrue(any_match(self.mut(f), r"llama-box port .* matches the pin url"))

    def test_env_must_be_identical_7(self):
        def changed(s):
            s["llama-gpu0"]["environment"]["GGML_SYCL_B50LINK"] = "0"
        def missing(s):
            del s["llama-gpu1"]["environment"]["LLAMA_KV_HOST_LAYERS"]
        def extra(s):
            s["llama-cpu"]["environment"]["GGML_SYCL_EXTRA_FLAG"] = "1"
        self.assertTrue(any_match(self.mut(changed), r"llama-gpu0 has the identical 7"))
        self.assertTrue(any_match(self.mut(missing), r"llama-gpu1 has the identical 7"))
        self.assertTrue(any_match(self.mut(extra), r"llama-cpu sets no other env"))

    def test_live_env_mismatch_fails(self):
        live = dict(PIN["topology"]["containerEnv"], GGML_SYCL_XCHG_CHUNKS="8")
        self.assertTrue(any_match(compose_fail(COMPOSE, live_env=live), r"live compose.b50.yaml env"))
        self.assertEqual(compose_fail(COMPOSE, live_env=dict(PIN["topology"]["containerEnv"])), [])

    def test_models_max_one_per_lane(self):
        def f(s):
            c = s["llama-box"]["command"]
            c[c.index("--models-max") + 1] = "2"
        self.assertTrue(any_match(self.mut(f), r"llama-box --models-max 1"))

    def test_models_preset_is_lane_file(self):
        def f(s):
            c = s["llama-gpu1"]["command"]
            c[c.index("--models-preset") + 1] = "/config/models.ini"
        self.assertTrue(any_match(self.mut(f), r"llama-gpu1 --models-preset"))

    def test_read_only_mounts(self):
        def f(s):
            s["llama-gpu0"]["volumes"][0] = "/srv/noevia-models/models:/models"
        self.assertTrue(any_match(self.mut(f), r"llama-gpu0 /models mount is read-only"))

    def test_container_name_and_image_and_services(self):
        self.assertTrue(any_match(self.mut(lambda s: s["llama-gpu0"].update(container_name="x")), r"has no container_name"))
        self.assertTrue(any_match(self.mut(lambda s: s["llama-gpu0"].update(image="other:tag")), r"image = pin engineTag"))
        self.assertTrue(any_match(self.mut(lambda s: s.pop("llama-cpu")), r"compose services"))
        self.assertTrue(any_match(self.mut(lambda s: s["llama-gpu1"].pop("healthcheck")), r"healthcheck"))


# ------------------------------------------------------------------ pin

class Pin(unittest.TestCase):
    def mut(self, fn):
        p = copy.deepcopy(PIN)
        fn(p, {l["lane"]: l for l in p["lanes"]})
        return pin_fail(p)

    def test_committed_pin_passes(self):
        self.assertEqual(pin_fail(PIN), [])

    def test_box_requires_both_drained(self):
        self.assertTrue(any_match(self.mut(lambda p, L: L["box"].update(requiresDrained=["gpu0"])), r"requiresDrained"))

    def test_box_is_idle_at_boot(self):
        self.assertTrue(any_match(self.mut(lambda p, L: L["box"].update(residentSlot="sota_local")), r"box is idle at boot"))

    def test_lane_url_loopback_and_unique(self):
        self.assertTrue(any_match(self.mut(lambda p, L: L["gpu1"].update(url="http://0.0.0.0:18101")), r"gpu1 url is loopback"))
        self.assertTrue(any_match(self.mut(lambda p, L: L["gpu1"].update(url="http://127.0.0.1:18100")), r"unique"))
        self.assertTrue(any_match(self.mut(lambda p, L: L["cpu"].update(url="http://127.0.0.1:18000")), r"not :18000"))

    def test_staging_ports_never_collide(self):
        def live(p, L):
            p["staging"]["lanes"]["gpu0"] = "http://127.0.0.1:18100"
        def facade(p, L):
            p["staging"]["lanes"]["box"] = "http://127.0.0.1:18000"
        def base(p, L):
            p["staging"]["lanes"]["cpu"] = "http://127.0.0.1:18088"
        for fn in (live, facade, base):
            self.assertTrue(any_match(self.mut(fn), r"staging .* not a live lane, facade or baseline port"))
        self.assertTrue(any_match(self.mut(lambda p, L: p["staging"].update(project=p["compose"]["project"])), r"staging project"))

    def test_blackout_window_pinned(self):
        self.assertTrue(any_match(self.mut(lambda p, L: p["staging"].update(blackoutUtc=["07:30", "09:30"])), r"blackoutUtc"))

    def test_restore_deadline(self):
        self.assertTrue(any_match(self.mut(lambda p, L: p["restore"].update(restoreDeadlineSec=700)), r"restore deadline"))

    def test_jobs_displace_gpu1_resident(self):
        self.assertTrue(any_match(self.mut(lambda p, L: p["jobs"]["image_gen"].update(displaces="code_rag")), r"displaces"))
        self.assertTrue(any_match(self.mut(lambda p, L: p["jobs"].pop("design_3d")), r"jobs has design_3d"))

    def test_npu_falls_back_to_cpu(self):
        self.assertTrue(any_match(self.mut(lambda p, L: L["npu"].update(fallbackLane="gpu1")), r"fallbackLane"))

    def test_resident_slot_lane_rules(self):
        self.assertTrue(any_match(self.mut(lambda p, L: L["gpu1"].update(residentSlot="retrieval")), r"retrieval may run on gpu1"))
        self.assertTrue(any_match(self.mut(lambda p, L: L["cpu"].update(residentSlot="code_rag")), r"on one lane|may run on cpu"))

    def test_rollback_points_at_single_container(self):
        self.assertTrue(any_match(self.mut(lambda p, L: p["rollback"].update(composeSha256="0" * 64)), r"rollback composeSha256"))
        self.assertTrue(any_match(self.mut(lambda p, L: p["rollback"].update(neverTouch=[])), r"neverTouch"))


# ------------------------------------------------------------------ lane INIs

NEUTRAL_INI = """version = 1
[*]
sleep-idle-seconds = 1800
threads = 4

[model-a]
# ae.slot = retrieval
# ae.lane = cpu
# ae.residency = resident
model = /models/a.gguf
device = none
n-gpu-layers = 0

[model-b]
# ae.slot = code_rag
# ae.lane = gpu0
# ae.residency = resident
# ae.vram-mib = 12000
# ae.vram-source = test
model = /models/b.gguf
n-gpu-layers = 99
split-mode = none
main-gpu = 0
cache-type-k = f16
cache-type-v = f16

[model-c]
# ae.lane = auto
model = /models/c.gguf

[model-d]
# ae.lane = gpu1
# ae.residency = on_demand
# ae.vram-mib = 5000
# ae.vram-source = test
model = /models/d.gguf
main-gpu = 1

[model-e]
# ae.slot = sota_local
# ae.lane = both
# ae.vram-mib-total = 20000
# ae.vram-source = test
model = /models/e.gguf
split-mode = layer

[model-f]
# ae.lane = cpu
model = /models/f.gguf
device = none
n-gpu-layers = 0
"""


class Derive(unittest.TestCase):
    def test_placement_by_annotation_not_name(self):
        out, unplaced, placed = dv.derive(NEUTRAL_INI, PIN)
        self.assertEqual(placed, {"gpu0": ["model-b"], "gpu1": ["model-c", "model-d"], "box": ["model-e"], "cpu": ["model-a"]})
        self.assertEqual(unplaced, ["model-f"])

    def test_auto_becomes_gpu1_on_demand_unmeasured(self):
        out, _, _ = dv.derive(NEUTRAL_INI, PIN)
        block = out["gpu1"].split("\n[model-c]\n")[1].split("[model-d]")[0]
        self.assertIn("# ae.lane = gpu1", block)
        self.assertIn("# ae.residency = on_demand", block)
        self.assertIn("# ae.vram-mib = unmeasured", block)

    def test_main_gpu_rewritten_to_container_index(self):
        out, _, _ = dv.derive(NEUTRAL_INI, PIN)
        block = out["gpu1"].split("\n[model-d]\n")[1]
        self.assertIn("main-gpu = 0", block)
        self.assertNotIn("main-gpu = 1\n", block)

    def test_resident_lanes_never_sleep(self):
        out, _, _ = dv.derive(NEUTRAL_INI, PIN)
        for ln in ("gpu0", "gpu1", "cpu"):
            self.assertNotIn("sleep-idle-seconds", out[ln], ln)
        self.assertIn("sleep-idle-seconds = 1800", out["box"])
        self.assertIn("split-mode = none\nmain-gpu = 0", out["gpu0"])
        self.assertIn("device = none\nn-gpu-layers = 0\nmmproj-device = none", out["cpu"])


class Inis(unittest.TestCase):
    """check_inis on a temp root holding copies of the config; models.ini edits are re-derived like a real change."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ae2-test-")
        shutil.copytree(os.path.join(ENGINE, "config"), os.path.join(self.tmp, "engine", "config"))
        self.pin = copy.deepcopy(PIN)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def path(self, rel):
        return os.path.join(self.tmp, "engine", "config", rel)

    def edit_models_ini(self, old, new, rederive=True):
        p = self.path("models.ini")
        text = read(p)
        self.assertIn(old, text)
        write(p, text.replace(old, new, 1))
        if rederive:
            out, _, _ = dv.derive(read(p), self.pin)
            for ln, body in out.items():
                write(self.path(f"models.{ln}.ini"), body)

    def run_check(self):
        rep = ck.ae1.Report()
        ck.check_inis(self.pin, self.tmp, rep)
        return rep

    def test_copy_passes(self):
        self.assertEqual(self.run_check().fail, [])

    def test_hand_edit_detected(self):
        p = self.path("models.gpu0.ini")
        write(p, "\n[extra]\n# ae.lane = gpu0\nmodel = /x.gguf\n", "a")
        self.assertTrue(any_match(self.run_check().fail, r"derive-lane-inis.py output"))

    def test_q4_kv_anywhere_fails(self):
        self.edit_models_ini("[LFM3-Omni-2B-Q8_0]\n# ae.lane = auto\nmodel = /models/LFM3-Omni-2B-Q8_0/LFM3-Omni-2B-Q8_0.gguf",
                             "[LFM3-Omni-2B-Q8_0]\n# ae.lane = auto\nmodel = /models/LFM3-Omni-2B-Q8_0/LFM3-Omni-2B-Q8_0.gguf\ncache-type-k = q4_0")
        fl = self.run_check().fail
        self.assertTrue(any_match(fl, r"no 4-bit KV"))
        self.assertTrue(any_match(fl, r"zero q4 KV lines"))

    def test_resident_over_cap_fails(self):
        self.edit_models_ini("# ae.vram-mib = 11991", "# ae.vram-mib = 15600")
        self.assertTrue(any_match(self.run_check().fail, r"15600 MiB < 15500|resident at rest on gpu0"))

    def test_unmeasured_resident_fails(self):
        self.edit_models_ini("# ae.vram-mib = 11991\n", "")
        self.assertTrue(any_match(self.run_check().fail, r"needs a measured"))

    def test_unplaced_must_be_listed(self):
        self.pin["unplaced"] = self.pin["unplaced"][:1]
        self.assertTrue(any_match(self.run_check().fail, r"unplaced"))

    def test_resident_preset_must_exist_and_carry_slot(self):
        L = {l["lane"]: l for l in self.pin["lanes"]}
        L["gpu0"]["residentPreset"] = "no-such-section"
        self.assertTrue(any_match(self.run_check().fail, r"gpu0 residentPreset is a section"))
        L["gpu0"]["residentPreset"] = None
        rep = self.run_check()
        self.assertEqual(rep.fail, [])
        self.assertTrue(any_match(rep.warn, r"gpu0 residentPreset unresolved"))

    def test_unresolved_gpu1_is_a_warning_not_a_failure(self):
        self.assertTrue(any_match(self.run_check().warn, r"gpu1 residentPreset unresolved"))


# ------------------------------------------------------------------ fdinfo parsing

class Fdinfo(unittest.TestCase):
    def test_sums_per_card_dedup_clients(self):
        txt = ("pos:\t0\ndrm-driver:\txe\ndrm-pdev:\t0000:04:00.0\ndrm-client-id:\t7\ndrm-resident-vram0:\t1048576 KiB\n\n"
               "drm-pdev:\t0000:04:00.0\ndrm-client-id:\t7\ndrm-resident-vram0:\t1048576 KiB\n\n"
               "drm-pdev:\t0000:04:00.0\ndrm-client-id:\t8\ndrm-resident-vram0:\t512 MiB\n\n"
               "drm-pdev:\t0000:08:00.0\ndrm-client-id:\t9\ndrm-resident-vram0:\t2097152 KiB\n")
        self.assertEqual(gl.parse_fdinfo(txt), {"0000:04:00.0": 1536, "0000:08:00.0": 2048})


# ------------------------------------------------------------------ gate script (fake docker records every call)

class Script(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ae2-script-")
        self.calls = os.path.join(self.tmp, "docker-calls.log")
        self.fake = os.path.join(self.tmp, "docker")
        with open(self.fake, "w") as f:
            f.write(f'#!/bin/sh\necho "$@" >> "{self.calls}"\nexit 0\n')
        os.chmod(self.fake, 0o755)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def run_script(self, *args, now="12:00"):
        env = dict(os.environ, AE_DOCKER=self.fake, AE_NOW_UTC=now, AE_GATE_DIR=os.path.join(self.tmp, "gate"))
        env.pop("AE_ROUTING_GATE_CMD", None)
        r = subprocess.run(["bash", SCRIPT, *args], capture_output=True, text=True, env=env, timeout=120)
        return r.returncode, r.stdout + r.stderr

    def docker_calls(self):
        return read(self.calls) if os.path.exists(self.calls) else ""

    def test_bash_syntax(self):
        self.assertEqual(subprocess.run(["bash", "-n", SCRIPT]).returncode, 0)

    def test_dry_run_is_default_offline_and_passes(self):
        for args in ((), ("--dry-run",)):
            rc, out = self.run_script(*args)
            self.assertEqual(rc, 0, out)
            self.assertIn("DRY-RUN PASS", out)
        self.assertEqual(self.docker_calls(), "")

    def test_staging_blackout_refused(self):
        for now in ("07:20", "08:00", "09:29", "2026-12-03T08:15:00Z"):
            rc, out = self.run_script("--staging", now=now)
            self.assertEqual(rc, 3, (now, out))
            self.assertIn("blackout", out)
        self.assertEqual(self.docker_calls(), "")

    def test_staging_outside_blackout_passes_guard_then_refuses_unresolved(self):
        for now in ("07:19", "09:30", "12:00"):
            rc, out = self.run_script("--staging", now=now)
            self.assertEqual(rc, 1, (now, out))
            self.assertIn("outside blackout", out)
            self.assertIn("unresolved resident", out)
        self.assertEqual(self.docker_calls(), "")

    def test_force_override_blocked_is_explicit(self):
        rc, out = self.run_script("--staging", "--force-override-blocked", now="08:00")
        self.assertEqual(rc, 1, out)
        self.assertIn("--force-override-blocked", out)
        self.assertIn("unresolved resident", out)
        self.assertEqual(self.docker_calls(), "")

    def test_promote_refusals(self):
        receipt = os.path.join(self.tmp, "r.json")
        with open(receipt, "w") as f:
            json.dump({"schema": PIN["gates"]["receiptSchema"], "pass": True, "engineTag": PIN["engineTag"],
                       "gates": {g: {"status": "pass"} for g in "ABCD"}, "shas": {"pin": "0" * 64}}, f)
        cases = [((), r"needs --receipt"), (("--receipt", receipt), r"--confirm"),
                 (("--receipt", receipt, "--confirm"), r"sha256 differ")]
        for extra, pat in cases:
            rc, out = self.run_script("--promote", *extra)
            self.assertEqual(rc, 1, out)
            self.assertRegex(out, pat)
        rc, out = self.run_script("--promote", "--receipt", receipt, "--confirm", now="08:00")
        self.assertEqual(rc, 3, out)
        self.assertEqual(self.docker_calls(), "")

    def test_promote_valid_receipt_still_needs_ready_facade(self):
        ctx = gl.Ctx(os.path.join(ENGINE, "LLAMA_PIN.json"), ROOT)
        receipt = os.path.join(self.tmp, "ok.json")
        with open(receipt, "w") as f:
            json.dump({"schema": PIN["gates"]["receiptSchema"], "pass": True, "engineTag": PIN["engineTag"],
                       "gates": {g: {"status": "pass"} for g in "ABCD"}, "shas": ctx.shas()}, f)
        rc, out = self.run_script("--promote", "--receipt", receipt, "--confirm")
        self.assertEqual(rc, 1, out)
        self.assertIn("matches the current pin", out)
        self.assertIn("facade not ready", out)
        self.assertEqual(self.docker_calls(), "")

    def test_receipt_with_failed_gate_refused(self):
        ctx = gl.Ctx(os.path.join(ENGINE, "LLAMA_PIN.json"), ROOT)
        receipt = os.path.join(self.tmp, "bad.json")
        gates = {g: {"status": "pass"} for g in "ABC"}
        gates["D"] = {"status": "fail"}
        with open(receipt, "w") as f:
            json.dump({"schema": PIN["gates"]["receiptSchema"], "pass": True, "engineTag": PIN["engineTag"],
                       "gates": gates, "shas": ctx.shas()}, f)
        rc, out = self.run_script("--promote", "--receipt", receipt, "--confirm")
        self.assertEqual(rc, 1, out)
        self.assertIn("gate D not pass", out)

    def test_live_rollback_needs_confirm(self):
        rc, out = self.run_script("--rollback")
        self.assertEqual(rc, 1, out)
        self.assertIn("--confirm", out)
        self.assertEqual(self.docker_calls(), "")

    def test_staging_rollback_is_compose_down_without_volumes(self):
        rc, out = self.run_script("--rollback", "--staging")
        self.assertEqual(rc, 0, out)
        calls = self.docker_calls().split()
        self.assertIn(PIN["staging"]["project"], calls)
        self.assertIn("down", calls)
        self.assertNotIn("-v", calls)
        self.assertNotIn("--volumes", calls)
        self.assertNotIn(PIN["compose"]["project"], calls)

    def test_usage_errors(self):
        self.assertEqual(self.run_script("--bogus")[0], 2)
        self.assertEqual(self.run_script("--promote", "--staging")[0], 2)
        self.assertEqual(self.run_script("--dry-run", "--promote")[0], 2)
        self.assertEqual(self.docker_calls(), "")


# ------------------------------------------------------------------ zero model names in code

class NoModelNames(unittest.TestCase):
    DENY = re.compile(r"qwen|gemma|bonsai|lfm|llama-?\d|mistral|phi-?\d|flash-next|inkling|deepseek-?(v|r)\d|gpt-\d|claude-|gemini-\d"
                      r"|nemotron|ternary|dspark", re.I)

    def test_code_has_no_model_names(self):
        # compose.dual-b50.yaml is data (its image tag is checked against the pin), so only code files are scanned.
        for fname in ("check-ae2-lanes.py", "derive-lane-inis.py", "ae2-gate-lib.py", "autoengine-gate-and-promote.sh"):
            with open(os.path.join(ENGINE, fname)) as f:
                hits = [ln for ln in f.read().splitlines() if self.DENY.search(ln)]
            self.assertEqual(hits, [], fname)


if __name__ == "__main__":
    unittest.main()
