"""AE-2 dual-B50 lane tests (stdlib unittest; run: python3 -m unittest tests/test_ae2_lanes.py).

Offline only: no docker (a fake binary or a fake Ctx.dk records every call), no GPU, no network (gl.http is replaced by
an in-process fake of the lane routers), no live file (every rollback/config/backup path is a temp dir).
"""
import collections
import contextlib
import copy
import datetime as dt
import importlib.util
import io
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from unittest import mock
from urllib.parse import urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "engine")
SCRIPT = os.path.join(ENGINE, "autoengine-gate-and-promote.sh")
SHIM = os.path.join(ROOT, "tests", "fake", "ae2_lib_shim.py")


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

    def run_script(self, *args, now="12:00", test_clock=True):
        env = dict(os.environ, AE_DOCKER=self.fake, AE_NOW_UTC=now, AE_GATE_DIR=os.path.join(self.tmp, "gate"))
        env.pop("AE_ROUTING_GATE_CMD", None)
        argv = [*args, "--allow-test-clock"] if test_clock else list(args)
        r = subprocess.run(["bash", SCRIPT, *argv], capture_output=True, text=True, env=env, timeout=120)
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
            json.dump(good_receipt(ctx), f)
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

    def test_test_clock_needs_explicit_flag(self):
        for args in (("--staging",), ("--promote", "--receipt", "/nonexistent", "--confirm")):
            rc, out = self.run_script(*args, test_clock=False)
            self.assertEqual(rc, 2, out)
            self.assertIn("--allow-test-clock", out)
        self.assertEqual(self.docker_calls(), "")

    def test_dry_run_refuses_live_flags(self):
        for extra in (("--confirm",), ("--receipt", "x.json"), ("--force-override-blocked",)):
            rc, out = self.run_script("--dry-run", *extra)
            self.assertEqual(rc, 2, (extra, out))
        self.assertEqual(self.run_script("--staging", "--confirm")[0], 2)
        self.assertEqual(self.docker_calls(), "")

    def test_usage_errors(self):
        self.assertEqual(self.run_script("--bogus")[0], 2)
        self.assertEqual(self.run_script("--promote", "--staging")[0], 2)
        self.assertEqual(self.run_script("--dry-run", "--promote")[0], 2)
        self.assertEqual(self.docker_calls(), "")


# ------------------------------------------------------------------ AE-2b hardening: fakes (no docker, no network, no GPU)

LIVE = PIN["rollback"]["container"]
LOADER = PIN["modelLoader"]["container"]
PCI0, PCI1 = PIN["lanes"][0]["pci"], PIN["lanes"][1]["pci"]


def fd_block(pci, cid, mib):
    return f"pos:\t0\ndrm-driver:\txe\ndrm-pdev:\t{pci}\ndrm-client-id:\t{cid}\ndrm-resident-vram0:\t{mib * 1024} KiB\n\n"


IDLE_LIVE = fd_block(PCI0, 1, 200) + fd_block(PCI1, 2, 180)
LIVE_ID = "3f9c2a7b11d4" + "0" * 52


class FakeTime:
    """Virtual clock for the lib's time.time()/time.sleep() so health/load waits finish instantly."""

    def __init__(self):
        self.t = 1_000_000.0
        self.lock = threading.Lock()

    def time(self):
        return self.t

    def sleep(self, s):
        with self.lock:
            self.t += s


class Clock:
    def __init__(self, hhmm="12:00"):
        self.set(hhmm)

    def set(self, hhmm):
        h, m = (int(x) for x in hhmm.split(":"))
        self.now = dt.datetime(2026, 12, 3, h, m, tzinfo=dt.timezone.utc)

    def __call__(self):
        return self.now


class World:
    """Fake llama-server router lanes, the :18088 baseline and the :18000 facade, behind gl.http."""

    def __init__(self):
        self.models = collections.defaultdict(dict)
        self.down, self.calls, self.hooks = set(), [], []
        self.load_status = "loaded"
        self.lock = threading.Lock()

    def http(self, method, url, body=None, timeout=600):
        u = urlparse(url)
        base, path = f"{u.scheme}://{u.netloc}", u.path
        model = (body or {}).get("model")
        with self.lock:
            self.calls.append((method, base, path, model))
        for h in list(self.hooks):
            h(method, base, path, model)
        if base in self.down:
            raise urllib.error.URLError("connection refused")
        if path == "/health":
            return {"status": "ok"}
        m = self.models[base]
        if path == "/models":
            return {"data": [{"id": k, "status": {"value": v}} for k, v in m.items()]}
        if path == "/models/load":
            m.clear()
            m[model] = self.load_status
            return {"success": True}
        if path == "/models/unload":
            if model not in m:
                raise urllib.error.HTTPError(url, 400, "model not loaded", {}, None)
            del m[model]
            return {"success": True}
        if path in ("/v1/chat/completions", "/v1/embeddings"):
            if model not in m:
                m.clear()
                m[model] = "loaded"
            if path == "/v1/embeddings":
                return {"data": [{"embedding": [0.6, 0.8, 0.0]}]}
            return {"choices": [{"message": {"content": "reply " + body["messages"][0]["content"][:24]}}]}
        raise urllib.error.URLError(f"404 {path}")


class FakeDocker:
    """Replaces Ctx.dk: records every call and answers like docker for the containers the lib touches."""

    def __init__(self, world, ctx):
        self.world, self.c = world, ctx
        self.calls, self.rules = [], []
        self.live = {"Status": "running", "Running": True, "Paused": False, "Restarting": False}
        self.live_fdinfo, self.live_exec_rc, self.live_inspect_rc = IDLE_LIVE, 0, 0
        self.loader = {"Status": "paused", "Running": True, "Paused": True, "Restarting": False}
        self.loader_env = [f"LLAMA_CONTAINERS={LIVE}", f"GPU_VRAM={LIVE}:6"]
        self.loader_inspect_rc = 0
        self.restart_live_with_lanes = False
        self.lock = threading.Lock()

    def __call__(self, *args, env=None, check=True, timeout=900):
        with self.lock:
            self.calls.append(args)
        rc, out, err = self.respond(args)
        if check and rc != 0:
            raise RuntimeError(f"docker {' '.join(args)} -> rc {rc}: {err}")
        return subprocess.CompletedProcess(["docker", *args], rc, out, err)

    def joined(self):
        return [" ".join(a) for a in self.calls]

    def lane_fdinfo(self, lane):
        st = self.c.staging_url(lane)
        busy = bool(self.world.models.get(st))
        if lane == "gpu0":
            return fd_block(PCI0, 11, 12000 if busy else 150)
        if lane == "gpu1":
            return fd_block(PCI1, 12, 6000 if busy else 150)
        if lane == "box":
            return fd_block(PCI0, 13, 9000 if busy else 90) + fd_block(PCI1, 14, 8500 if busy else 90)
        return ""

    def respond(self, args):
        for pred, res in self.rules:
            if pred(args):
                return res
        a0 = args[0]
        if a0 == "image":
            return 0, "sha256:fake\n", ""
        if a0 == "inspect":
            name = args[1]
            if name == LIVE:
                if self.live_inspect_rc:
                    return self.live_inspect_rc, "", "permission denied"
                return 0, json.dumps([{"Id": LIVE_ID, "State": self.live, "Config": {"Env": []}}]), ""
            if name == LOADER:
                if self.loader_inspect_rc:
                    return self.loader_inspect_rc, "", "error during connect"
                return 0, json.dumps([{"State": self.loader, "Config": {"Env": self.loader_env}}]), ""
            return 1, "", f"Error: No such object: {name}"
        if a0 == "exec":
            cid = args[1]
            if cid == LIVE:
                if self.live_exec_rc:  # partial output, no end marker: must still refuse on the rc
                    return self.live_exec_rc, self.live_fdinfo, "OCI runtime exec failed"
                return 0, self.live_fdinfo + "AE_FDINFO_END\n", ""
            return 0, self.lane_fdinfo(cid.replace("cid-", "")) + "AE_FDINFO_END\n", ""
        if a0 == "compose":
            if "ps" in args:
                svc = args[-1]
                lane = next(ln for ln, l in self.c.lanes.items() if l.get("service") == svc)
                return 0, f"cid-{lane}\n", ""
            if "stop" in args and PIN["rollback"]["service"] in args:
                self.live.update(Status="exited", Running=False)
            elif "up" in args and PIN["rollback"]["service"] in args:
                self.live.update(Status="running", Running=True)
            elif "up" in args and self.restart_live_with_lanes:
                self.live.update(Status="running", Running=True)
            return 0, "", ""
        return 0, "", ""


def harness_pin(tmp, facade_ready=False):
    """Temp pin: gpu1 resident filled from its INI data, rollback/config/backup/lease paths in tmp. No live path."""
    p = copy.deepcopy(PIN)
    L = {l["lane"]: l for l in p["lanes"]}
    secs = gl.Ctx(os.path.join(ENGINE, "LLAMA_PIN.json"), ROOT).ini_sections("gpu1")
    L["gpu1"]["residentPreset"] = next(s[0] for s in secs if s[0] != "*")
    cfg = os.path.join(tmp, "config")
    os.makedirs(cfg)
    for ln in ("gpu0", "gpu1", "box", "cpu"):
        for _, _, keys in gl.Ctx(os.path.join(ENGINE, "LLAMA_PIN.json"), ROOT).ini_sections(ln):
            for v in keys.values():
                if v.startswith("/config/"):
                    write(os.path.join(cfg, v[len("/config/"):]), "stub\n")
    live = os.path.join(tmp, "live")
    os.makedirs(live)
    compose_b50, models_ini = os.path.join(live, "compose.b50.yaml"), os.path.join(cfg, "models.ini")
    write(compose_b50, "services: {llama: {}}\n")
    write(models_ini, "version = 1\n[*]\n")
    rb = p["rollback"]
    rb.update(compose=compose_b50, composeFiles=[compose_b50], modelsIni=models_ini,
              composeSha256=gl.sha256_file(compose_b50), modelsIniSha256=gl.sha256_file(models_ini),
              backupRoot=os.path.join(tmp, "backups"))
    p["compose"].update(configDir=cfg, liveTarget=os.path.join(live, "compose.dual-b50.yaml"))
    lease = os.path.join(tmp, "lease.json")
    p["maintenance"]["leaseFile"] = lease
    p["facade"]["ready"] = facade_ready
    pin_path = os.path.join(tmp, "pin.json")
    write(pin_path, json.dumps(p, indent=2))
    return pin_path, compose_b50, models_ini, lease


def lease_doc(scopes=("staging", "promote"), until="2026-12-03T18:00:00Z", **over):
    lease = {"schema": PIN["maintenance"]["leaseSchema"], "container": LIVE, "scopes": list(scopes), "until": until,
             "by": "test"}
    lease.update(over)
    return lease


def good_receipt(ctx):
    return {"schema": PIN["gates"]["receiptSchema"], "pass": True, "engineTag": PIN["engineTag"],
            "gates": {**{g: {"status": "pass"} for g in "ABC"}, "D": {"status": "pass", "reloadTimeoutSec": 120}},
            "shas": ctx.shas(), "router": {"commit": "0123abcd", "build": "test"}}


class Harness(unittest.TestCase):
    """Temp pin (gpu1 resident filled from its INI data, rollback/config/backup paths in a temp dir), fake docker + http + time."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ae2b-")
        self.pin_path, self.compose_b50, self.models_ini, self.lease = harness_pin(self.tmp)
        self.clock = Clock("12:00")
        self.write_lease()
        self.c = gl.Ctx(self.pin_path, ROOT, clock=self.clock)
        self.world = World()
        self.dk = FakeDocker(self.world, self.c)
        self.c.dk = self.dk
        self._http, self._time = gl.http, gl.time
        gl.http, gl.time = self.world.http, FakeTime()
        self.gate_dir = os.path.join(self.tmp, "gate")
        verdict = os.path.join(self.tmp, "verdict.sh")
        write(verdict, "#!/bin/sh\necho routing eval done\necho '" + json.dumps(
            {"verdict": "pass", "slotAgreement": 0.97, "evictionsPer50": 1, "routerCommit": "0123abcd4567",
             "routerBuild": "slot-router 0.1.0"}) + "'\n")
        os.chmod(verdict, 0o755)
        self.env = mock.patch.dict(os.environ, {"AE_ROUTING_GATE_CMD": verdict}, clear=False)
        self.env.start()
        for k in ("AE_NOW_UTC", "AE_RELOAD_TIMEOUT_SEC", "AE_KEEP_STAGING", "AE_BASELINE_URL"):
            os.environ.pop(k, None)
        self.out = io.StringIO()
        self.redirect = contextlib.redirect_stdout(self.out)
        self.redirect.__enter__()

    def tearDown(self):
        self.redirect.__exit__(None, None, None)
        self.env.stop()
        gl.http, gl.time = self._http, self._time
        gl.set_log_file(None)
        shutil.rmtree(self.tmp)

    def write_lease(self, scopes=("staging", "promote"), until="2026-12-03T18:00:00Z", **over):
        write(self.lease, json.dumps(lease_doc(scopes, until, **over)))

    def receipt(self):
        files = sorted(f for f in os.listdir(self.gate_dir) if f.startswith("receipt-"))
        self.assertEqual(len(files), 1, files)
        return json.loads(read(os.path.join(self.gate_dir, files[0])))

    def staging(self):
        return gl.staging_run(self.c, self.gate_dir)


# ------------------------------------------------------------------ clock + blackout (R4, R5)

class Blackout(unittest.TestCase):
    def test_strict_hhmm(self):
        self.assertEqual(gl.parse_hhmm("00:00"), 0)
        self.assertEqual(gl.parse_hhmm("23:59"), 1439)
        for bad in ("24:00", "7:20", "99:99", "12:60", "", "12:00Z", " 12:00", "12-00", None, 1200):
            with self.assertRaises(gl.ClockError, msg=repr(bad)):
                gl.parse_hhmm(bad)

    def test_window_and_midnight_wrap(self):
        s, e = gl.parse_window(["07:20", "09:30"])
        self.assertEqual([gl.in_window(gl.parse_hhmm(t), s, e) for t in ("07:19", "07:20", "09:29", "09:30")],
                         [False, True, True, False])
        s, e = gl.parse_window(["22:00", "02:00"])
        self.assertEqual([gl.in_window(gl.parse_hhmm(t), s, e) for t in ("21:59", "22:00", "23:59", "00:00", "01:59", "02:00")],
                         [False, True, True, True, True, False])
        for bad in (["08:00", "08:00"], ["08:00"], ["08:00", "25:00"], "08:00-09:00"):
            with self.assertRaises(gl.ClockError, msg=repr(bad)):
                gl.parse_window(bad)

    def test_test_clock_needs_flag(self):
        c = gl.Ctx(os.path.join(ENGINE, "LLAMA_PIN.json"), ROOT)
        with mock.patch.dict(os.environ, {"AE_NOW_UTC": "08:00"}):
            with self.assertRaises(gl.ClockError):
                c.blackout_state()
            self.assertTrue(c.test_clock_in_use())
            c.allow_test_clock = True
            self.assertEqual(c.blackout_state()[:2], (True, "08:00"))

    def run_lib(self, *argv, env=None):
        out = io.StringIO()
        with mock.patch.dict(os.environ, env or {}, clear=False), contextlib.redirect_stdout(out):
            if not env or "AE_NOW_UTC" not in env:
                os.environ.pop("AE_NOW_UTC", None)
            rc = gl.main(list(argv))
        return rc, out.getvalue()

    def test_blackout_subcommand(self):
        self.assertEqual(self.run_lib("--allow-test-clock", "blackout", env={"AE_NOW_UTC": "08:00"})[0], 3)
        self.assertEqual(self.run_lib("--allow-test-clock", "blackout", env={"AE_NOW_UTC": "2026-12-03T09:30:00Z"})[0], 0)
        for bad in ("24:00", "7:20", "99:99", "12:60", "2026-13-01T08:00Z", "garbage"):
            rc, out = self.run_lib("--allow-test-clock", "blackout", env={"AE_NOW_UTC": bad})
            self.assertEqual(rc, 2, (bad, out))
        rc, out = self.run_lib("blackout", env={"AE_NOW_UTC": "12:00"})
        self.assertEqual(rc, 2, out)
        self.assertIn("--allow-test-clock", out)

    def test_staging_and_promote_refuse_a_test_clock(self):
        fake_dir = tempfile.mkdtemp(prefix="ae2b-dk-")
        try:
            calls = os.path.join(fake_dir, "calls")
            fake = os.path.join(fake_dir, "docker")
            write(fake, f'#!/bin/sh\necho "$@" >> "{calls}"\nexit 0\n')
            os.chmod(fake, 0o755)
            for argv, env in ((("staging-run",), {"AE_NOW_UTC": "12:00"}), (("--allow-test-clock", "staging-run"), {}),
                              (("promote",), {"AE_NOW_UTC": "12:00"}), (("--allow-test-clock", "promote"), {})):
                rc, out = self.run_lib("--gate-dir", fake_dir, *argv, env=dict(env, AE_DOCKER=fake))
                self.assertEqual(rc, 2, (argv, out))
                self.assertIn("system clock only", out)
            self.assertFalse(os.path.exists(calls))
        finally:
            shutil.rmtree(fake_dir)


# ------------------------------------------------------------------ staging (R3, R4, R6, R7, R10)

class Staging(Harness):
    def test_happy_path_all_gates_pass(self):
        rc = self.staging()
        r = self.receipt()
        self.assertEqual(rc, 0, json.dumps(r["gates"], indent=1)[:3000])
        self.assertTrue(r["pass"])
        self.assertEqual(r["router"], {"commit": "0123abcd4567", "build": "slot-router 0.1.0"})
        self.assertEqual(r["gates"]["A"]["lanes"]["box"]["mismatches"], [])
        self.assertEqual(r["gates"]["A"]["lanes"]["box"]["preset"], self.c.box_preset())
        box = r["gates"]["B"]["box"]
        self.assertEqual(box["status"], "pass")
        self.assertEqual(set(box["peakMiB"]), {PCI0, PCI1})
        self.assertEqual(r["gates"]["D"]["reloadTimeoutSec"], 120)
        self.assertTrue(all(x["ok"] for x in r["gates"]["D"]["restores"]))
        j = self.dk.joined()
        self.assertTrue(any(x.startswith("compose -p noevia-ae2-staging") and x.endswith("down") for x in j))
        self.assertFalse(any("-v" in a or "--volumes" in a for a in self.dk.calls))
        phases = re.findall(r"guard (.+?): ok \(UTC 12:00, blackout 07:20-09:30Z, lease staging, live idle\)", self.out.getvalue())
        want = ["staging-preflight", "staging-up", "gate-A", "gate-A box", "gate-B", "gate-B box", "gate-C",
                *[f"gate-C round {i}" for i in range(12)], "gate-C box cycle 0", "gate-C box cycle 1", "gate-D routing"]
        self.assertEqual(phases, want)

    def test_gate_a_box_parity_never_loads_box_next_to_baseline(self):
        base, bx = PIN["staging"]["baselineUrl"], PIN["staging"]["lanes"]["box"]
        pbox = self.c.box_preset()
        bad = []

        def hook(method, b, path, model):
            if b == bx and path == "/models/load" and self.world.models.get(base, {}).get(pbox):
                bad.append("box loaded while the baseline holds it")
        self.world.hooks.append(hook)
        self.staging()
        self.assertEqual(bad, [])

    def test_unreadable_live_fdinfo_refuses_before_any_vram(self):
        for setup in (lambda d: setattr(d, "live_exec_rc", 1),
                      lambda d: setattr(d, "live_fdinfo", ""),
                      lambda d: setattr(d, "live_fdinfo", f"drm-pdev:\t{PCI0}\ndrm-client-id:\t1\n\n"),
                      lambda d: setattr(d, "live_inspect_rc", 1),
                      lambda d: d.live.update(Status="exited", Running=False)):
            self.dk.calls.clear()
            self.dk.live_exec_rc, self.dk.live_fdinfo, self.dk.live_inspect_rc = 0, IDLE_LIVE, 0
            self.dk.live.update(Status="running", Running=True)
            setup(self.dk)
            self.assertEqual(self.staging(), 4, self.out.getvalue()[-600:])
            self.assertFalse(any(a[0] in ("image", "compose") for a in self.dk.calls), self.dk.joined())
        self.assertIn("fail-closed", self.out.getvalue())

    def test_busy_live_refuses(self):
        self.dk.live_fdinfo = fd_block(PCI0, 1, 13000) + fd_block(PCI1, 2, 100)
        self.assertEqual(self.staging(), 4)
        self.assertIn("holds", self.out.getvalue())

    def test_lease_required(self):
        for lease in (None, {"until": "2026-12-03T11:00:00Z"}, {"scopes": ["promote"]}, {"container": "other"},
                      {"until": "soon"}, {"schema": "x"}):
            self.dk.calls.clear()
            if lease is None:
                os.remove(self.lease)
            else:
                self.write_lease(**lease)
            self.assertEqual(self.staging(), 4, lease)
            self.assertFalse(any(a[0] == "compose" for a in self.dk.calls))
        self.assertIn("maintenance lease", self.out.getvalue())

    def test_blackout_at_start_refuses(self):
        self.clock.set("07:20")
        self.assertEqual(self.staging(), 3)
        self.assertEqual(self.dk.calls, [])

    def test_mid_run_blackout_tears_down(self):
        bx = PIN["staging"]["lanes"]["box"]

        def hook(method, b, path, model):
            if b == bx and path == "/models/load":
                self.clock.set("07:25")
        self.world.hooks.append(hook)
        rc = self.staging()
        r = self.receipt()
        self.assertEqual(rc, 3)
        self.assertFalse(r["pass"])
        self.assertIn("blackout", r["gates"]["error"])
        self.assertTrue(self.dk.joined()[-1].endswith("down"), self.dk.joined()[-3:])

    def test_mid_run_blackout_crossing_midnight_window(self):
        p = json.loads(read(self.pin_path))
        p["staging"]["blackoutUtc"] = ["23:50", "00:30"]
        write(self.pin_path, json.dumps(p))
        self.c = gl.Ctx(self.pin_path, ROOT, clock=self.clock)
        self.dk.c = self.c
        self.c.dk = self.dk
        self.clock.set("20:00")
        self.write_lease(until="2026-12-04T06:00:00Z")

        def hook(method, b, path, model):
            if path == "/models/unload":
                self.clock.set("00:05")
        self.world.hooks.append(hook)
        self.assertEqual(self.staging(), 3)
        self.assertIn("inside the blackout 23:50-00:30Z", self.out.getvalue())

    def test_live_wakes_mid_run_aborts(self):
        g1 = PIN["staging"]["lanes"]["gpu1"]

        def hook(method, b, path, model):
            if b == g1 and path == "/v1/chat/completions":
                self.dk.live_fdinfo = fd_block(PCI0, 1, 9000) + fd_block(PCI1, 2, 100)
        self.world.hooks.append(hook)
        self.assertEqual(self.staging(), 4)
        self.assertFalse(self.receipt()["pass"])
        self.assertTrue(self.dk.joined()[-1].endswith("down"))

    def test_routing_needs_structured_verdict(self):
        cases = {"exit 0 no json": "echo all good", "verdict fail": "echo '{\"verdict\": \"fail\"}'",
                 "low agreement": "echo '" + json.dumps({"verdict": "pass", "slotAgreement": 0.9, "evictionsPer50": 0,
                                                       "routerCommit": "abcdef1", "routerBuild": "b"}) + "'",
                 "no commit": "echo '" + json.dumps({"verdict": "pass", "slotAgreement": 0.99, "evictionsPer50": 0,
                                                   "routerBuild": "b"}) + "'",
                 "rc 1": "echo '" + json.dumps({"verdict": "pass", "slotAgreement": 0.99, "evictionsPer50": 0,
                                               "routerCommit": "abcdef1", "routerBuild": "b"}) + "'; exit 1"}
        for name, cmd in cases.items():
            shutil.rmtree(self.gate_dir, ignore_errors=True)
            os.environ["AE_ROUTING_GATE_CMD"] = cmd
            self.assertEqual(self.staging(), 1, name)
            d = self.receipt()["gates"]["D"]
            self.assertEqual(d["routing"]["status"], "fail", name)
            self.assertTrue(d["routing"]["reasons"], name)
        os.environ.pop("AE_ROUTING_GATE_CMD")
        shutil.rmtree(self.gate_dir, ignore_errors=True)
        self.assertEqual(self.staging(), 1)
        self.assertIn("not set", self.receipt()["gates"]["D"]["routing"]["reason"])

    def test_reload_must_complete_within_realistic_timeout(self):
        self.world.load_status = "loading"  # /models never reports loaded after a load call
        self.assertEqual(self.staging(), 1)
        d = self.receipt()["gates"]["D"]
        self.assertEqual(d["status"], "fail")
        self.assertTrue(d["restores"] and not any(x["ok"] for x in d["restores"]))
        self.world.load_status = "loaded"
        shutil.rmtree(self.gate_dir)
        os.environ["AE_RELOAD_TIMEOUT_SEC"] = "30"
        self.assertEqual(self.staging(), 1)
        d = self.receipt()["gates"]["D"]
        self.assertEqual(d["status"], "fail")
        self.assertTrue(any("not realistic" in w for w in d["reasons"]))

    def test_box_split_must_cover_both_cards(self):
        orig = self.dk.lane_fdinfo
        self.dk.lane_fdinfo = lambda lane: (fd_block(PCI0, 13, 15000) if lane == "box" and self.world.models.get(
            PIN["staging"]["lanes"]["box"]) else orig(lane))
        self.assertEqual(self.staging(), 1)
        box = self.receipt()["gates"]["B"]["box"]
        self.assertEqual(box["status"], "fail")
        self.assertIn("per-card peaks", box["reason"])


# ------------------------------------------------------------------ promote (R1, R2) + rollback (R8) + recover

class Promote(Harness):
    def promote(self):
        return gl.promote(self.c)

    def svc_calls(self):
        return [x for x in self.dk.joined() if x.startswith("compose")]

    def state(self):
        root = os.path.join(self.tmp, "backups")
        d = sorted(x for x in os.listdir(root) if os.path.isfile(os.path.join(root, x, "manifest.json")))[-1]
        return json.loads(read(os.path.join(root, d, "state.json")))["phase"]

    def test_happy_path(self):
        self.assertEqual(self.promote(), 0, self.out.getvalue()[-800:])
        self.assertEqual(self.state(), "promoted")
        j = self.svc_calls()
        self.assertTrue(j[0].endswith("stop llama"), j)
        self.assertIn("up -d llama-gpu0 llama-gpu1 llama-box llama-cpu", j[1])
        self.assertFalse(self.dk.live["Running"])

    def assert_rolled_back(self, rc):
        self.assertEqual(rc, 4, self.out.getvalue()[-1500:])
        self.assertEqual(self.state(), "rolled-back")
        j = self.svc_calls()
        self.assertTrue(any(" rm -s -f llama-gpu0 llama-gpu1 llama-box llama-cpu" in x for x in j), j)
        self.assertTrue(j[-1].endswith("up -d llama"), j)
        self.assertTrue(self.dk.live["Running"])

    def test_up_failure_rolls_back(self):
        self.dk.rules.append((lambda a: "up" in a and "llama-gpu0" in a, (1, "", "port is already allocated")))
        self.assert_rolled_back(self.promote())
        self.assertIn("port is already allocated", self.out.getvalue())

    def test_unhealthy_lane_rolls_back(self):
        self.world.down.add(PIN["lanes"][1]["url"])
        self.assert_rolled_back(self.promote())
        self.assertIn("not healthy", self.out.getvalue())

    def test_signal_during_up_rolls_back(self):
        fired = []

        def sig(a):
            if "up" in a and "llama-gpu0" in a and not fired:
                fired.append(1)
                os.kill(os.getpid(), signal.SIGTERM)
            return False
        self.dk.rules.append((sig, None))
        self.assert_rolled_back(self.promote())
        self.assertIn("Interrupted", self.out.getvalue())
        self.assertIs(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)

    def test_blackout_between_stop_and_up_rolls_back(self):
        def at_stop(a):
            if "stop" in a:
                self.clock.set("07:21")
            return False
        self.dk.rules.append((at_stop, None))
        self.assert_rolled_back(self.promote())

    def test_model_loader_restarting_single_container_rolls_back(self):
        self.dk.restart_live_with_lanes = True
        self.assert_rolled_back(self.promote())
        self.assertIn("running again next to the lanes", self.out.getvalue())

    def test_rollback_failure_reports_alert(self):
        self.dk.rules.append((lambda a: "up" in a and "llama-gpu0" in a, (1, "", "boom")))
        self.world.down.add("http://" + PIN["facade"]["public"])
        self.assertEqual(self.promote(), 5)
        self.assertEqual(self.state(), "rollback-failed")
        self.assertIn("ALERT", self.out.getvalue())

    def test_model_loader_guard_fails_closed(self):
        self.dk.loader.update(Status="running", Running=True, Paused=False)
        self.assertEqual(self.promote(), 6)
        self.assertIn("still drives", self.out.getvalue())
        self.dk.loader_inspect_rc = 1
        self.assertEqual(self.promote(), 6)
        self.assertIn("fail-closed", self.out.getvalue())
        self.assertFalse(any("stop" in a for a in self.dk.calls))
        self.assertFalse(os.path.isdir(os.path.join(self.tmp, "backups")))

    def test_model_loader_repointed_or_stopped_passes(self):
        self.dk.loader.update(Status="running", Running=True, Paused=False)
        self.dk.loader_env = ["LLAMA_CONTAINERS=lane-router", "GPU_VRAM=lane-router:6"]
        self.assertEqual(self.c.require_loader_quiesced(), "repointed")
        self.dk.loader.update(Status="exited", Running=False)
        self.assertEqual(self.c.require_loader_quiesced(), "exited")
        self.dk.loader_inspect_rc = 1
        self.dk.rules.append((lambda a: a[:2] == ("inspect", LOADER), (1, "", "Error: No such object: x")))
        self.assertEqual(self.c.require_loader_quiesced(), "absent")

    def test_promote_lease_and_blackout_refuse_before_stop(self):
        self.write_lease(scopes=["staging"])
        self.assertEqual(self.promote(), 6)
        self.write_lease()
        self.clock.set("08:00")
        self.assertEqual(self.promote(), 3)
        self.assertEqual(self.dk.calls and [a for a in self.dk.calls if a[0] == "compose"], [])

    # ---------------------------------------------------------------- rollback (R8)
    def backup(self):
        self.assertEqual(self.promote(), 0)
        self.dk.calls.clear()

    def test_rollback_snapshots_then_restores(self):
        self.backup()
        good = read(self.models_ini)
        write(self.models_ini, good + "[edited-after-promote]\n")
        drifted = read(self.models_ini)
        self.assertEqual(gl.rollback(self.c), 0, self.out.getvalue()[-800:])
        self.assertEqual(read(self.models_ini), good)
        root = os.path.join(self.tmp, "backups")
        snaps = [d for d in os.listdir(root) if d.startswith("pre-rollback-")]
        self.assertEqual(len(snaps), 1)
        self.assertEqual(read(os.path.join(root, snaps[0], "models.ini")), drifted)
        meta = json.loads(read(os.path.join(root, snaps[0], "snapshot.json")))
        self.assertEqual(meta["files"][self.models_ini], gl.sha256_file(os.path.join(root, snaps[0], "models.ini")))
        self.assertTrue(self.svc_calls()[-1].endswith("up -d llama"))

    def test_rollback_refuses_without_backup(self):
        write(self.models_ini, "drifted\n")
        self.assertEqual(gl.rollback(self.c), 1)
        self.assertEqual(self.dk.calls, [])
        self.assertEqual(read(self.models_ini), "drifted\n")
        self.assertIn("no promote backup", self.out.getvalue())

    def test_rollback_refuses_when_backup_file_missing_or_wrong(self):
        self.backup()
        root = os.path.join(self.tmp, "backups")
        bdir = os.path.join(root, sorted(os.listdir(root))[-1])
        write(self.models_ini, "drifted\n")
        os.remove(os.path.join(bdir, "models.ini"))
        self.assertEqual(gl.rollback(self.c), 1)
        self.assertIn("is missing", self.out.getvalue())
        write(os.path.join(bdir, "models.ini"), "tampered\n")
        self.assertEqual(gl.rollback(self.c), 1)
        self.assertIn("does not match the pinned sha256", self.out.getvalue())
        self.assertEqual(self.dk.calls, [])
        self.assertEqual(read(self.models_ini), "drifted\n")

    def test_recover_after_abnormal_exit(self):
        self.backup()
        root = os.path.join(self.tmp, "backups")
        bdir = os.path.join(root, sorted(x for x in os.listdir(root) if not x.startswith("pre-"))[-1])
        gl._state(bdir, "promoted")
        self.assertEqual(gl.recover(self.c), 0)
        self.assertEqual(self.dk.calls, [])
        gl._state(bdir, "starting")
        self.dk.live.update(Status="exited", Running=False)
        self.assertEqual(gl.recover(self.c), 0)
        self.assertEqual(self.state(), "rolled-back")
        self.assertTrue(self.dk.live["Running"])

    def test_receipt_binds_router_commit(self):
        r = good_receipt(self.c)
        r.pop("router")
        path = os.path.join(self.tmp, "r.json")
        write(path, json.dumps(r))
        self.assertEqual(gl.receipt_verify(self.c, path), 1)
        self.assertIn("no router commit", self.out.getvalue())
        r["router"] = {"commit": "0123abcd", "build": "x"}
        write(path, json.dumps(r))
        self.assertEqual(gl.receipt_verify(self.c, path), 0)


# ------------------------------------------------------------------ checker: memory budget, clock, reload (R5, R6, R10)

class HardeningChecks(unittest.TestCase):
    def test_mem_limit_sum_within_host_budget(self):
        self.assertEqual(compose_fail(COMPOSE), [])
        d = copy.deepcopy(COMPOSE)
        d["services"]["llama-box"]["mem_limit"] = d["services"]["llama-box"]["memswap_limit"] = "40g"
        self.assertTrue(any_match(compose_fail(d), r"mem_limit sum 68 GiB <= memLimitBudgetGiB 56"))
        d = copy.deepcopy(COMPOSE)
        d["services"]["llama-cpu"]["memswap_limit"] = "16g"
        self.assertTrue(any_match(compose_fail(d), r"llama-cpu memswap_limit = mem_limit"))
        for budget in (96, 64, 57):  # never the whole host: at least 8 GiB stay with the host (N7)
            p = copy.deepcopy(PIN)
            p["compose"]["memLimitBudgetGiB"] = budget
            self.assertTrue(any_match(pin_fail(p), r"memLimitBudgetGiB <= hostRamGiB - 8 GiB"), budget)

    def test_committed_lane_caps_sum_to_56_of_64(self):
        self.assertEqual(PIN["compose"]["hostRamGiB"], 64)
        self.assertEqual(PIN["compose"]["memLimitBudgetGiB"], 56)
        caps = {n: COMPOSE["services"][n]["mem_limit"] for n in ("llama-gpu0", "llama-gpu1", "llama-box", "llama-cpu")}
        self.assertEqual(sum(int(v.rstrip("g")) for v in caps.values()), 56, caps)

    def test_pin_blackout_strict_and_reload_realistic(self):
        for bo in (["07:20", "24:00"], ["7:20", "09:30"], ["09:30", "09:30"]):
            p = copy.deepcopy(PIN)
            p["staging"]["blackoutUtc"] = bo
            self.assertTrue(any_match(pin_fail(p), r"strict HH:MM"), bo)
        for rt in (30, 0, "120", 601):
            p = copy.deepcopy(PIN)
            p["restore"]["reloadTimeoutSec"] = rt
            self.assertTrue(any_match(pin_fail(p), r"reloadTimeoutSec"), rt)

    def test_guards_configured_in_pin(self):
        p = copy.deepcopy(PIN)
        p.pop("maintenance")
        self.assertTrue(any_match(pin_fail(p), r"maintenance leaseFile"))
        p = copy.deepcopy(PIN)
        p["modelLoader"]["targetsEnv"] = []
        self.assertTrue(any_match(pin_fail(p), r"modelLoader container"))


# ------------------------------------------------------------------ AE-2c: Opus AE-2b delta findings N1-N7 (issue #6)

class DeadStdout:
    """stdout after an SSH drop: every write fails with EIO, like a hung-up pty."""

    def write(self, _s):
        raise OSError(5, "Input/output error")

    def flush(self):
        raise OSError(5, "Input/output error")


class AE2cPromote(Harness):
    def run_dirs(self):
        root = os.path.join(self.tmp, "backups")
        return sorted(d for d in os.listdir(root) if gl.RUN_ID_RE.match(d))

    def phase(self, d):
        return json.loads(read(os.path.join(self.tmp, "backups", d, "state.json")))["phase"]

    # ---------------------------------------------------------------- N1
    def test_refusals_are_rc6_so_rc1_only_means_crash(self):
        self.assertEqual(gl.PROMOTE_RC["refused"], 6)
        self.assertEqual(gl.PROMOTE_RC["crashed"], 1)
        self.assertNotIn(1, [v for k, v in gl.PROMOTE_RC.items() if k != "crashed"])
        self.dk.loader.update(Status="running", Running=True, Paused=False)
        self.assertEqual(gl.promote(self.c), 6)  # pre-preflight refusal
        self.dk.loader.update(Status="paused", Paused=True)
        self.dk.rules.append((lambda a: a[:2] == ("inspect", LOADER) and self.run_dirs_exist(), (1, "", "error during connect")))
        self.assertEqual(gl.promote(self.c), 6)  # refused at promote-stop, after the backup dir exists
        self.assertEqual(self.phase(self.run_dirs()[-1]), "refused")
        self.assertTrue(self.dk.live["Running"])

    def run_dirs_exist(self):
        return os.path.isdir(os.path.join(self.tmp, "backups"))

    def test_eio_on_stdout_during_recovery_still_rolls_back(self):
        """Opus N1 repro: lanes up fails, then stdout dies (SSH drop, EIO) right at 'PROMOTE FAILED'. Before AE-2c
        log() raised OSError out of the handler, promote crashed with rc 1 and llama-1 stayed stopped."""
        self.dk.rules.append((lambda a: "up" in a and "llama-gpu0" in a, (1, "", "port is already allocated")))
        orig = gl.log

        def dying_log(msg):
            if "PROMOTE FAILED" in msg:
                sys.stdout = DeadStdout()
            orig(msg)
        gl.log = dying_log
        saved = sys.stdout
        try:
            rc = gl.promote(self.c)
        finally:
            gl.log, sys.stdout = orig, saved
        self.assertEqual(rc, 4)
        self.assertTrue(self.dk.live["Running"])
        d = self.run_dirs()[-1]
        self.assertEqual(self.phase(d), "rolled-back")
        plog = read(os.path.join(self.tmp, "backups", d, "promote.log"))
        self.assertIn("PROMOTE FAILED", plog)
        self.assertIn("ROLLBACK done", plog)

    def test_log_never_raises(self):
        saved = sys.stdout
        try:
            for exc in (OSError(5, "EIO"), BrokenPipeError(32, "EPIPE"), ValueError("I/O operation on closed file")):
                class Bad:
                    def write(self, _s, e=exc):
                        raise e

                    def flush(self, e=exc):
                        raise e
                sys.stdout = Bad()
                gl.log("still fine")
        finally:
            sys.stdout = saved

    # ---------------------------------------------------------------- N3
    def test_recover_is_bound_to_the_active_run(self):
        self.assertEqual(gl.promote(self.c), 0)
        old = self.run_dirs()[-1]
        gl._state(os.path.join(self.tmp, "backups", old), "stopping")  # an older run left a stale state
        newer = "20991231T235959Z-42"
        os.makedirs(os.path.join(self.tmp, "backups", newer))  # a newer run died before writing anything else
        self.dk.calls.clear()
        self.assertEqual(gl.recover(self.c), 0)  # unbound: newest run dir wins, even without manifest/state
        self.c.run_id = newer
        self.assertEqual(gl.recover(self.c), 0)  # bound to the run that crashed
        self.c.run_id = "20991231T235959Z-43"
        self.assertEqual(gl.recover(self.c), 0)  # bound run never made a backup dir
        self.assertEqual(self.dk.calls, [])
        self.assertEqual(self.phase(old), "stopping")
        self.c.run_id = old
        self.dk.live.update(Status="exited", Running=False)
        self.assertEqual(gl.recover(self.c), 0)  # bound to the run that really stopped llama-1: rolls back
        self.assertTrue(self.dk.live["Running"])

    def test_state_json_is_written_before_the_manifest(self):
        seen = []
        orig = gl._install

        def spy(src, dst):
            bd = self.run_dirs()[-1]
            seen.append((self.phase(bd), os.path.exists(os.path.join(self.tmp, "backups", bd, "manifest.json"))))
            return orig(src, dst)
        gl._install = spy
        try:
            self.c.run_id = "20261203T120000Z-7"
            self.assertEqual(gl.promote(self.c), 0)
        finally:
            gl._install = orig
        self.assertEqual(seen[0], ("preparing", False))
        self.assertEqual(self.run_dirs(), ["20261203T120000Z-7"])

    def test_run_id_is_validated(self):
        for bad in ("../x", "20261203", "20261203T120000Z-x", "a/b"):
            self.assertEqual(gl.main(["--pin", self.pin_path, "--run-id", bad, "recover"]), 2, bad)

    # ---------------------------------------------------------------- N4
    def test_reload_timeout_env_only_lowers_the_pin(self):
        for env, want in (("99999", 120), ("121", 120), ("60", 60), ("", 120), ("x", 0)):
            with mock.patch.dict(os.environ, {"AE_RELOAD_TIMEOUT_SEC": env}):
                self.assertEqual(self.c.reload_timeout(), want, env)

    def test_receipt_reload_timeout_bound_to_pin(self):
        path = os.path.join(self.tmp, "r.json")
        for rt, ok in ((120, True), (60, True), (121, False), (99999, False), (30, False), (None, False), ("120", False)):
            r = good_receipt(self.c)
            r["gates"]["D"]["reloadTimeoutSec"] = rt
            write(path, json.dumps(r))
            self.assertEqual(gl.receipt_verify(self.c, path), 0 if ok else 1, rt)
        self.assertIn("reloadTimeoutSec 121 is not within (30, pin 120]", self.out.getvalue())

    # ---------------------------------------------------------------- N5
    def test_model_loader_targeting_by_service_or_id_is_a_hit(self):
        self.dk.loader.update(Status="running", Running=True, Paused=False)
        for env in (["LLAMA_CONTAINERS=llama"], ["GPU_VRAM=llama:6"], ["LLAMA_CONTAINERS=http://llama:8080"],
                    [f"LLAMA_CONTAINERS={LIVE_ID[:12]}"], [f"GPU_VRAM={LIVE_ID}:6"], [f"LLAMA_CONTAINERS=/{LIVE}"],
                    [f"LLAMA_CONTAINERS=lane-router,{LIVE_ID[:16].upper()}"]):
            self.dk.loader_env = env
            with self.assertRaises(gl.Blocked, msg=env):
                self.c.require_loader_quiesced()
        for env in (["LLAMA_CONTAINERS=lane-router", "GPU_VRAM=lane-router:6"], ["LLAMA_CONTAINERS=llama-gpu0,llama-box"],
                    [f"LLAMA_CONTAINERS={LIVE_ID[:8]}"], ["OTHER=llama"]):
            self.dk.loader_env = env
            self.assertEqual(self.c.require_loader_quiesced(), "repointed", env)

    def test_model_loader_check_fails_closed_when_live_id_unreadable(self):
        self.dk.loader.update(Status="running", Running=True, Paused=False)
        self.dk.loader_env = ["LLAMA_CONTAINERS=lane-router"]
        self.dk.live_inspect_rc = 1
        with self.assertRaises(gl.Blocked):
            self.c.require_loader_quiesced()
        self.dk.rules.append((lambda a: a[:2] == ("inspect", LIVE), (1, "", "Error: No such object: x")))
        self.assertEqual(self.c.require_loader_quiesced(), "repointed")

    # ---------------------------------------------------------------- N6
    def test_promote_refused_when_worst_case_does_not_fit(self):
        self.clock.set("06:50")  # 30 min before the blackout; promote's worst case is longer
        self.assertGreater(self.c.phase_worst_sec("promote-stop"), 30 * 60)
        self.assertEqual(gl.promote(self.c), 3)
        self.assertIn("worst case", self.out.getvalue())
        self.assertFalse(any("stop" in a for a in self.dk.calls))
        self.assertTrue(self.dk.live["Running"])


class AE2cStaging(Harness):
    # ---------------------------------------------------------------- N2
    def test_signal_tears_staging_down(self):
        bx = PIN["staging"]["lanes"]["box"]
        for keep in ("0", "1"):
            shutil.rmtree(self.gate_dir, ignore_errors=True)
            self.dk.calls.clear()
            fired = []

            def hook(method, b, path, model):
                if b == bx and path == "/models/load" and not fired:
                    fired.append(1)
                    os.kill(os.getpid(), signal.SIGTERM)
            self.world.hooks[:] = [hook]
            with mock.patch.dict(os.environ, {"AE_KEEP_STAGING": keep}):
                rc = self.staging()
            self.assertEqual(rc, 1, keep)
            r = self.receipt()
            self.assertFalse(r["pass"])
            self.assertIn("interrupted", r["gates"]["error"])
            j = self.dk.joined()
            self.assertTrue(j[-1].startswith("compose -p noevia-ae2-staging") and j[-1].endswith("down"), j[-3:])
            self.assertIs(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)
            self.assertIs(signal.getsignal(signal.SIGHUP), signal.SIG_DFL)

    # ---------------------------------------------------------------- N6
    def test_staging_refused_when_up_does_not_fit(self):
        self.clock.set("07:00")  # 20 min left; staging-up alone may take 300 s + 300 s per lane
        self.assertEqual(self.staging(), 3)
        self.assertIn("staging-up: worst case", self.out.getvalue())
        self.assertFalse(any(a[0] == "compose" and "up" in a for a in self.dk.calls))

    def test_box_cycle_refused_when_it_cannot_finish_before_blackout(self):
        g0 = PIN["staging"]["lanes"]["gpu0"]

        def hook(method, b, path, model):
            if b == g0 and path == "/v1/chat/completions" and self.clock.now.hour == 12 and \
                    any("guard gate-C round 11: ok" in x for x in self.out.getvalue().splitlines()):
                self.clock.set("07:05")  # 15 min left: a round (120 s) fits, a box cycle does not
        self.world.hooks.append(hook)
        self.assertEqual(self.staging(), 3)
        self.assertIn("gate-C box cycle 0: worst case", self.out.getvalue())
        self.assertTrue(self.dk.joined()[-1].endswith("down"))

    def test_force_skips_the_budget_with_a_warning(self):
        self.clock.set("07:00")
        self.c.force = True
        self.c.guard("staging-up")
        self.assertIn("continuing on --force-override-blocked", self.out.getvalue())


class ShellRecovery(unittest.TestCase):
    """The real shell + the real gate library (through tests/fake/ae2_lib_shim.py: harness pin, file-backed fake docker,
    in-process fake HTTP, fixed 12:00 clock). Reproduces Opus N1/N2 at the process level."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ae2c-sh-")
        self.pin_path, _, _, lease = harness_pin(self.tmp, facade_ready=True)
        write(lease, json.dumps(lease_doc()))
        self.state = os.path.join(self.tmp, "docker-state.json")
        write(self.state, json.dumps({"live": {"Status": "running", "Running": True, "Paused": False, "Restarting": False},
                                      "calls": [], "procs": []}))
        self.receipt = os.path.join(self.tmp, "receipt.json")
        write(self.receipt, json.dumps(good_receipt(gl.Ctx(self.pin_path, ROOT))))
        self.backups = os.path.join(self.tmp, "backups")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def env(self, mode):
        env = dict(os.environ, AE_GATE_LIB=SHIM, AE_SHIM_PIN=self.pin_path, AE_SHIM_STATE=self.state, AE_SHIM_MODE=mode,
                   AE_GATE_DIR=os.path.join(self.tmp, "gate"), AE_LIVE_COMPOSE="/nonexistent", AE_DOCKER="/bin/false")
        for k in ("AE_NOW_UTC", "AE_ROUTING_GATE_CMD", "AE_KEEP_STAGING", "AE_RELOAD_TIMEOUT_SEC", "AE_PIN"):
            env.pop(k, None)
        return env

    def run_sh(self, mode, *args):
        r = subprocess.run(["bash", SCRIPT, *args], capture_output=True, text=True, env=self.env(mode), timeout=300)
        return r.returncode, r.stdout + r.stderr

    def docker(self):
        return json.loads(read(self.state))

    def runs(self):
        return sorted(d for d in os.listdir(self.backups) if gl.RUN_ID_RE.match(d))

    def phase(self, d):
        return json.loads(read(os.path.join(self.backups, d, "state.json")))["phase"]

    def test_ssh_drop_eio_during_promote_brings_llama_back(self):
        """The operator's SSH session drops while promote is starting the lanes: the pty dies (every write is EIO)
        and the whole foreground process group gets SIGHUP. llama-1 must end up running again."""
        master, slave = os.openpty()
        p = subprocess.Popen(["bash", SCRIPT, "--promote", "--receipt", self.receipt, "--confirm"], stdin=slave,
                             stdout=slave, stderr=slave, env=self.env("sshdrop"), start_new_session=True, close_fds=True)
        os.close(slave)
        out, closed, end = b"", False, time.time() + 240
        while time.time() < end and p.poll() is None:
            if not closed and os.path.exists(self.state + ".up"):
                os.close(master)  # hang up the terminal: writes to it now fail with EIO
                closed = True
                write(self.state + ".closed", "")
                continue
            if closed:
                time.sleep(0.05)
                continue
            r, _, _ = select.select([master], [], [], 0.1)
            if r:
                try:
                    out += os.read(master, 65536)
                except OSError:
                    pass
        rc = p.wait(timeout=60)
        if not closed:
            os.close(master)
        self.assertTrue(closed, out.decode(errors="replace")[-2000:])
        self.assertEqual(rc, 4, out.decode(errors="replace")[-2000:])
        st = self.docker()
        self.assertTrue(st["live"]["Running"], st["calls"])
        self.assertTrue(st["calls"][-1].endswith("up -d llama"), st["calls"][-3:])
        d = self.runs()[-1]
        self.assertEqual(self.phase(d), "rolled-back")
        plog = read(os.path.join(self.backups, d, "promote.log"))
        self.assertIn("PROMOTE FAILED", plog)
        self.assertIn("Interrupted", plog)

    def test_crash_in_recovery_path_runs_recover(self):
        rc, out = self.run_sh("crash-recovery", "--promote", "--receipt", self.receipt, "--confirm")
        self.assertEqual(rc, 1, out[-2000:])
        self.assertIn("promote ended abnormally (rc 1): running the recovery handler", out)
        st = self.docker()
        self.assertIn("recover", st["procs"])
        self.assertTrue(st["live"]["Running"], st["calls"])
        self.assertEqual(self.phase(self.runs()[-1]), "rolled-back")

    def test_crash_before_manifest_never_uses_an_older_backup(self):
        old = os.path.join(self.backups, "20261201T000000Z")
        os.makedirs(old)
        write(os.path.join(old, "manifest.json"), "{}")
        write(os.path.join(old, "state.json"), json.dumps({"phase": "stopping"}))  # stale, from an earlier run
        rc, out = self.run_sh("crash-before-manifest", "--promote", "--receipt", self.receipt, "--confirm")
        self.assertEqual(rc, 1, out[-2000:])
        self.assertIn("promote ended abnormally (rc 1): running the recovery handler", out)
        self.assertIn("recovery handler done", out)
        st = self.docker()
        self.assertFalse([c for c in st["calls"] if c.startswith("compose")], st["calls"])
        self.assertTrue(st["live"]["Running"])
        self.assertEqual(self.phase("20261201T000000Z"), "stopping")
        self.assertEqual(self.phase(self.runs()[-1]), "preparing")
        self.assertIn("nothing to do", out)

    def test_promote_refusal_skips_recover(self):
        write(json.loads(read(self.pin_path))["maintenance"]["leaseFile"], json.dumps(lease_doc(scopes=["staging"])))
        rc, out = self.run_sh("", "--promote", "--receipt", self.receipt, "--confirm")
        self.assertEqual(rc, 1, out[-2000:])
        self.assertIn("nothing stopped", out)
        self.assertNotIn("recover", self.docker()["procs"])

    def test_staging_hard_kill_tears_down_from_the_shell(self):
        rc, out = self.run_sh("staging-kill", "--staging")
        self.assertEqual(rc, 137, out[-2000:])
        st = self.docker()
        downs = [(p, c) for p, c in zip(st["procs"], st["calls"]) if c.endswith(" down")]
        self.assertEqual(downs and downs[-1][0], "staging-down", downs)
        self.assertIn("noevia-ae2-staging", downs[-1][1])
        self.assertNotIn(" -v", downs[-1][1])
        self.assertTrue(any(c.endswith(" up -d") and "noevia-ae2-staging" in c for c in st["calls"]), st["calls"])
        self.assertIn("making sure the staging project is down", out)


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
