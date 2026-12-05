"""live_run tests: fake host (docker/curl/sysfs/proc/journal all injected), no docker, no GPU.
Run: ~/bin/devrun python3 -m unittest tests.test_live_run"""
import datetime as dt
import json
import os
import re
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, ROOT)
import live_run as lr  # noqa: E402

EXAMPLE = os.path.join(ROOT, "tools", "live_plans", "frozen.example.json")
FILLER = ["The ferry timetable was printed on grey card.", "Rain came in from the west in the afternoon."]
DEV = [{"PathOnHost": "/dev/dri/renderD128"}, {"PathOnHost": "/dev/dri/renderD129"}]


class FakeHost:
    """Scripted host. `cmds` records every command; docker state lives in attributes."""

    def __init__(self, start="2026-11-14T09:58:00"):
        self.t = dt.datetime.fromisoformat(start).replace(tzinfo=dt.timezone.utc)
        self.cmds = []
        self.prod_running = True
        self.prod_devs = DEV
        self.prod_mem = "34359738368"
        self.prod_started = "2026-11-14T03:11:00.5Z"
        self.prod_health = "healthy"
        self.live_exists = False
        self.live_running = False
        self.live_oom = False
        self.fail = set()               # command prefixes that return rc 1
        self.mem_gb = 50.0
        self.disk_gb = 300.0
        self.listen = ""
        self.screens = "There is a screen on:\n\t1.prod-restore-watchdog\t(Detached)"
        self.models = [{"id": "m1", "status": {"value": "unloaded"}}]
        self.idle = "gt-c6"
        self.journal = ""
        self.vram_host = ""
        self.image_ok = True
        self.prod_logs = ""
        self.pause = True
        self.running_files = []
        self.http = {}                  # url -> (code, body)
        self.live_health = 200
        self.healthy_only_with = None   # substring of the docker run argv; the server is healthy only for such a run
        self.live_args = ""
        self.live_dies = False          # the container exits right after `docker run`
        self.extra_gpu = []             # other running containers with /dev/dri mapped (e.g. a left-over ae-run)
        self.files = set()              # extra paths that exist (e.g. the NEXT flag)

    # ---- clock
    def now(self):
        return self.t

    def sleep(self, s):
        self.t += dt.timedelta(seconds=s)

    # ---- files
    def mem_available_gb(self):
        return self.mem_gb

    def disk_free_gb(self, path):
        return self.disk_gb

    def exists(self, path):
        return (path.endswith("queue/PAUSE") and self.pause) or path in self.files

    def listdir(self, path):
        if path.endswith("evals/running"):
            return list(self.running_files)
        if path == "/proc":
            return ["1", "4242"]
        if path in ("/proc/1/fdinfo",):
            return []
        if path == "/proc/4242/fdinfo":
            return ["7"]
        return None

    def read(self, path):
        if path.endswith("gtidle/idle_status"):
            return self.idle + "\n"
        if path == "/proc/4242/fdinfo/7":
            return self.vram_host
        if path == "/proc/4242/comm":
            return "llama-server\n"
        if path == EXAMPLE:
            return open(EXAMPLE).read()
        try:
            with open(path) as f:       # real files only for the runner's own state dir
                return f.read()
        except OSError:
            return None

    def readlink(self, path):
        return "/sys/devices/pci0000:00/0000:04:00.0"

    def http_get(self, url, timeout=10):
        if url in self.http:
            return self.http[url]
        if url.endswith(":18300/health"):
            if self.healthy_only_with and self.healthy_only_with not in self.live_args:
                return 0, "refused"
            return (self.live_health, "{}") if self.live_running else (0, "refused")
        if url == lr.ROUTER_MODELS:
            return 200, json.dumps({"data": self.models})
        return 0, "unreachable"

    # ---- commands
    def spawn(self, argv, timeout=60):
        """Background job stand-in: runs at spawn time (the order in `cmds` is the start order)."""
        res = self.run(argv, timeout)
        self.killed = getattr(self, "killed", 0)
        host = self

        class Job:
            def wait(self):
                return res

            def kill(self):
                host.killed += 1
        return Job()

    def run(self, argv, timeout=60):
        self.cmds.append(list(argv))
        key = " ".join(argv)
        if any(key.startswith(p) for p in self.fail):
            return 1, "scripted failure"
        if argv[0] == "docker":
            return self.docker(argv[1:])
        if argv[0] == "screen":
            return 0, self.screens
        if argv[0] == "ss":
            return 0, self.listen
        if argv[0] == "journalctl":
            return 0, self.journal
        if argv[0] == "fincore":
            return 0, "1000 1000\n"
        return 0, "ok"

    def docker(self, a):
        if a[0] == "ps":
            names = ["noevia-inference-embed-1"] + list(self.extra_gpu)
            if self.prod_running:
                names.append(lr.PROD)
            if self.live_exists:
                names.append(lr.LIVE)
            if "|" not in " ".join(a):                 # --format {{.Names}}
                return 0, "\n".join(names)
            return 0, "\n".join(f"{n}|Up 5 hours" for n in names)
        if a[0] == "inspect":
            tgt = a[1] if a[1] != "-f" else a[3]
            fmt = a[3] if a[1] != "-f" else a[2]
            if tgt == lr.PROD and "Health" in fmt:
                return 0, self.prod_health
            if tgt == lr.PROD and "State.Running" in fmt and "Devices" not in fmt:
                return 0, "true" if self.prod_running else "false"
            if tgt == lr.PROD:
                return 0, "\t".join([json.dumps(self.prod_devs), self.prod_mem, self.prod_mem, self.prod_started,
                                     "true" if self.prod_running else "false"])
            if tgt == lr.LIVE:
                if not self.live_exists:
                    return 1, "No such object"
                return 0, f"{'true' if self.live_running else 'false'}|{'true' if self.live_oom else 'false'}|0"
            if tgt == "noevia-inference-embed-1":
                return 0, "[]"
            if tgt in self.extra_gpu:
                return 0, json.dumps(DEV)
        if a[0] == "image":
            return (0, "sha256:x") if self.image_ok else (1, "No such image")
        if a[0] == "stop" and a[1] == lr.PROD:
            self.prod_running = False
            return 0, lr.PROD
        if a[0] == "stop" and lr.LIVE in a:
            self.live_running = False
            return 0, lr.LIVE
        if a[0] == "start" and a[1] == lr.PROD:
            self.prod_running = True
            self.prod_started = "2026-11-14T13:00:00Z"
            return 0, lr.PROD
        if a[0] == "rm":
            self.live_exists = self.live_running = False
            return 0, ""
        if a[0] == "run":
            self.live_exists = True
            self.live_running = not self.live_dies
            self.live_args = " ".join(a)
            return 0, "abc123"
        if a[0] == "logs":
            return 0, self.prod_logs
        if a[0] == "exec":
            return 0, ""
        return 1, "unhandled " + " ".join(a)


class FakeClient:
    """llama-server stand-in: answers the needle questions from the prompt itself."""

    def __init__(self, n_ctx=135168, timeout_big=False, wrong=False):
        self.n_ctx_v, self.timeout_big, self.wrong = n_ctx, timeout_big, wrong
        self.calls = []

    def n_ctx(self):
        return self.n_ctx_v

    def count_tokens(self, text):
        return len(text) // 4

    def stream(self, messages, max_tokens, timeout, cache_prompt=True, ignore_eos=False, tools=None):
        content = messages[0]["content"]
        self.calls.append((len(content), timeout, ignore_eos))
        if self.timeout_big and len(content) > 200_000:
            raise TimeoutError("prefill exceeded cap")
        if ignore_eos:
            return {"text": "story", "completion_tokens": 192, "ttft_s": 0.5, "tg": 20.0, "tg_server": 20.1,
                    "prompt_tokens": len(content) // 4, "timings": {}}
        vault = re.findall(r"vault (\d+)\. Reply", content)[-1]
        code = re.search(rf"Vault {vault} access code: ([A-Z]+-\d+)\.", content).group(1)
        first = len(self.calls) == 1
        return {"text": "WRONG-0000" if self.wrong else code, "completion_tokens": 8, "ttft_s": 300.0 if first else 1.5,
                "prompt_tokens": len(content) // 4, "timings": {"cache_n": 0 if first else len(content) // 4 - 50}}


def checks_ok(c, model, log):
    return {"checks": {"speed": {"tg_4k": 27.0, "tg_short": 28.0}, "chat": {}, "tools": {"call_ok": True, "followup_ok": True}},
            "crashes": 0, "mem": [], "errors": {}, "card_gib": 16.0, "vram_peak_gib": {}, "overall": "PASS"}


def make_runner(host, **kw):
    d = tempfile.mkdtemp(prefix="liverun-")
    kw.setdefault("watchdog_interval", 1e6)
    kw.setdefault("make_client", lambda base: FakeClient())
    kw.setdefault("checks_fn", checks_ok)
    r = lr.Runner(host, d, kw.pop("frozen", EXAMPLE), filler=FILLER, gid="993", **kw)
    return r


def docker_cmds(host):
    return [" ".join(c[1:]) for c in host.cmds if c[0] == "docker"]


class FrozenTests(unittest.TestCase):
    def test_example_parses_and_builds_launch(self):
        fz = lr.load_frozen(EXAMPLE)
        self.assertEqual(fz["image"], "autoengine-llama:51da580-live")
        a = lr.build_run_argv(fz, "27b", "993")
        s = " ".join(a)
        self.assertIn("--name ae-live", s)
        self.assertIn("-p 127.0.0.1:18300:8080", s)
        self.assertIn("-e GGML_SYCL_IQ4NL_NCOLS=1", s)
        self.assertNotIn("B50LINK", s)
        self.assertIn("-c 135168", s)
        self.assertIn("--cache-ram 2048", s)
        self.assertNotIn("--memory", s)
        self.assertEqual(a.count("--cache-ram"), 1)
        fn = " ".join(lr.build_run_argv(fz, "flashnext", "993"))
        self.assertIn("--memory=50g --memory-swap=50g", fn)
        self.assertIn("--memory-reservation=44g --memory-swappiness=0 --ulimit memlock=-1", fn)
        self.assertIn("-c 65536", fn)
        self.assertIn("-c 34816", " ".join(lr.build_run_argv(fz, "27b", "993", ctx=lr.RETRY_CTX)))
        self.assertIn("--n-cpu-moe 42", fn)
        self.assertNotIn(" --rm", fn)

    def test_draft_ubatch_flag(self):
        """council r5 item 3: models.<k>.draft_ubatch adds --spec-draft-n-ubatch where a draft head runs; absent = unchanged."""
        fz = lr.load_frozen(EXAMPLE)
        base = lr.build_run_argv(fz, "flashnext", "993")
        self.assertNotIn("--spec-draft-n-ubatch", base)
        fz["models"]["flashnext"]["draft_ubatch"] = 256
        a = lr.build_run_argv(fz, "flashnext", "993")
        self.assertEqual(a[a.index("--spec-draft-n-ubatch") + 1], "256")
        self.assertEqual(a.count("--spec-draft-n-ubatch"), 1)
        self.assertEqual([x for x in a if x != "--spec-draft-n-ubatch" and x != "256"], [x for x in base if x != "256"])
        fz["models"]["27b"]["draft_ubatch"] = 256       # no --model-draft in this entry: nothing to size
        self.assertNotIn("--spec-draft-n-ubatch", lr.build_run_argv(fz, "27b", "993"))

    def test_draft_ubatch_rejected_when_not_positive_int(self):
        for bad in (0, -1, "256", True):
            self.assertIn("draft_ubatch", self._bad(lambda d, b=bad: d["models"]["flashnext"].update(draft_ubatch=b)))

    def test_cache_ram_added_when_missing(self):
        fz = lr.load_frozen(EXAMPLE)
        i = fz["models"]["27b"]["flags"].index("--cache-ram")
        del fz["models"]["27b"]["flags"][i:i + 2]
        self.assertIn("--cache-ram 2048", " ".join(lr.build_run_argv(fz, "27b")))

    def _bad(self, mutate):
        fz = json.load(open(EXAMPLE))
        mutate(fz)
        p = os.path.join(tempfile.mkdtemp(), "f.json")
        json.dump(fz, open(p, "w"))
        with self.assertRaises(lr.FrozenError) as cm:
            lr.load_frozen(p)
        return str(cm.exception)

    def test_rejections(self):
        self.assertIn("schema", self._bad(lambda d: d.update(schema=2)))
        self.assertIn("image", self._bad(lambda d: d.pop("image")))
        self.assertIn("must not contain --port", self._bad(lambda d: d["models"]["27b"]["flags"].extend(["--port", "1"])))
        self.assertIn("unknown model", self._bad(lambda d: d["models"].update(x={})))
        self.assertIn("memory_gb", self._bad(lambda d: d["models"]["flashnext"].update(memory_gb="50g")))
        self.assertIn("-c", self._bad(lambda d: d["models"]["27b"].update(flags=["-ngl", "99"])))
        with self.assertRaises(lr.FrozenError):
            lr.load_frozen("/nonexistent/frozen.json")


class PreflightTests(unittest.TestCase):
    def run_pf(self, **attrs):
        h = FakeHost()
        for k, v in attrs.items():
            setattr(h, k, v)
        r = make_runner(h)
        rc = r.preflight()
        log = open(r.log_path).read()
        return rc, log, h

    def test_pass(self):
        rc, log, h = self.run_pf()
        self.assertEqual(rc, 0, log)
        self.assertIn("VERDICT preflight: PASS", log)
        self.assertNotIn("docker stop", " ".join(docker_cmds(h)))

    def test_each_failure(self):
        cases = {
            "PAUSE": dict(pause=False),
            "evals/running": dict(running_files=["0042-x.job"]),
            "prod-restore-watchdog": dict(screens="No Sockets found"),
            "MemAvailable": dict(mem_gb=12.0),
            "free <": dict(disk_gb=5.0),
            "port 18300": dict(listen="LISTEN 0 4096 127.0.0.1:18300 0.0.0.0:*"),
            "not unloaded": dict(models=[{"id": "Kev", "status": {"value": "loaded"}}]),
            "gt-c6": dict(idle="gt-c0"),
            "does not exist": dict(image_ok=False),
            "already exists": dict(live_exists=True),
            "is not running": dict(prod_running=False),
        }
        for needle, attrs in cases.items():
            with self.subTest(needle):
                rc, log, _ = self.run_pf(**attrs)
                self.assertEqual(rc, 1)
                self.assertIn(needle, log)

    def test_transient_c0_allowed(self):
        h = FakeHost()
        seq = iter(["gt-c0", "gt-c6", "gt-c6", "gt-c6", "gt-c6", "gt-c6"] * 2)
        h.read = lambda p, _o=h.read: (next(seq) + "\n") if p.endswith("idle_status") else _o(p)
        r = make_runner(h)
        self.assertEqual(r.preflight(), 0)

    def test_gpu_idle_sampled_six_times_two_seconds_apart(self):
        h = FakeHost()
        t0 = h.t
        r = make_runner(h)
        r.gpu_idle_samples()
        self.assertEqual((h.t - t0).total_seconds(), 10.0)

    def test_bad_frozen_fails(self):
        h = FakeHost()
        r = make_runner(h, frozen="/nonexistent.json")
        self.assertEqual(r.preflight(), 1)
        self.assertIn("frozen.json", open(r.log_path).read())

    def test_apt_daily_restart_warns(self):
        h = FakeHost()
        h.prod_started = "2026-11-14T06:22:41.1Z"
        r = make_runner(h)
        self.assertEqual(r.preflight(), 0)
        self.assertIn("apt-daily", open(r.log_path).read())


class StopProdTests(unittest.TestCase):
    def test_stops_only_prod_and_records_mapping(self):
        h = FakeHost()
        r = make_runner(h)
        self.assertEqual(r.stop_prod(), 0)
        stops = [c for c in docker_cmds(h) if c.startswith(("stop", "rm", "kill", "restart", "compose"))]
        self.assertEqual(stops, [f"stop {lr.PROD}"])
        rec = json.load(open(os.path.join(r.state_dir, "prod.json")))
        self.assertEqual(rec["memory"], h.prod_mem)
        self.assertEqual(rec["devices"], ["/dev/dri/renderD128", "/dev/dri/renderD129"])

    def test_gpu0_vram_user_fails(self):
        h = FakeHost()
        h.vram_host = "drm-pdev:\t04:00.0\ndrm-resident-vram0:\t4096 KiB\n".replace("04:00.0", "0000:04:00.0")
        r = make_runner(h)
        self.assertEqual(r.stop_prod(), 1)
        self.assertIn("VRAM users", open(r.log_path).read())

    def test_vram_on_gpu1_is_not_gpu0(self):
        h = FakeHost()
        h.vram_host = "drm-pdev:\t0000:08:00.0\ndrm-resident-vram0:\t4096 KiB\n"
        self.assertEqual(make_runner(h).stop_prod(), 0)

    def test_docker_stop_failure(self):
        h = FakeHost()
        h.fail = {"docker stop"}
        self.assertEqual(make_runner(h).stop_prod(), 1)

    def test_time_guards(self):
        for start, ok in (("2026-11-14T09:20:00", False), ("2026-11-14T09:40:00", False), ("2026-11-14T09:56:00", True),
                          ("2026-11-14T12:50:00", False)):
            with self.subTest(start):
                h = FakeHost(start)
                self.assertEqual(make_runner(h).stop_prod(), 0 if ok else 1)
                if not ok:
                    self.assertNotIn(f"stop {lr.PROD}", docker_cmds(h))

    def test_busy_production_waits_then_proceeds(self):
        h = FakeHost("2026-11-14T09:56:00")
        h.prod_logs = "srv  log_server_r: request: POST /v1/chat/completions 200\n"
        r = make_runner(h)
        t0 = h.t
        self.assertEqual(r.stop_prod(), 0)
        self.assertGreaterEqual((h.t - t0).total_seconds(), 1800)      # waited the full bounded 30 min


class WatchdogTests(unittest.TestCase):
    def armed(self, **attrs):
        h = FakeHost("2026-11-14T10:30:00")
        h.prod_running = False
        h.live_exists = h.live_running = True
        for k, v in attrs.items():
            setattr(h, k, v)
        r = make_runner(h)
        r.arm()
        r.expect_live = True
        return r, h

    def test_quiet_is_none(self):
        r, _ = self.armed()
        self.assertIsNone(r.watchdog_check())

    def test_each_trigger(self):
        cases = {
            "running again": dict(prod_running=True),
            "kernel error": dict(journal="xe 0000:04:00.0: [drm] *ERROR* GT0: reset failed\n"),
            "MemAvailable": dict(mem_gb=17.0),
            "exited unexpectedly": dict(live_running=False),
            "OOM-killed": dict(live_running=False, live_oom=True),
            "exited unexpectedly (no container)": dict(live_exists=False, live_running=False),
        }
        for name, attrs in cases.items():
            with self.subTest(name):
                r, _ = self.armed(**attrs)
                self.assertIsNotNone(r.watchdog_check())

    def test_clock_deadline(self):
        r, h = self.armed()
        h.t = h.t.replace(hour=12, minute=45)
        self.assertIn("12:45Z", r.watchdog_check())

    def test_two_consecutive_failed_health_checks(self):
        r, h = self.armed()
        self.assertIsNone(r.watchdog_check())          # healthy: arms the health counter
        h.live_health = 503
        self.assertIsNone(r.watchdog_check())          # first failure
        self.assertIn("2 consecutive", r.watchdog_check())

    def test_single_health_failure_recovers(self):
        r, h = self.armed()
        r.watchdog_check()
        h.live_health = 503
        r.watchdog_check()
        h.live_health = 200
        self.assertIsNone(r.watchdog_check())
        h.live_health = 503
        self.assertIsNone(r.watchdog_check())

    def test_not_armed_never_aborts(self):
        h = FakeHost()
        r = make_runner(h)
        h.mem_gb = 1.0
        self.assertIsNone(r.watchdog_check())

    def test_abort_is_rm_then_start_and_once(self):
        r, h = self.armed()
        r.abort_restore("test")
        r.abort_restore("again")
        cmds = docker_cmds(h)
        self.assertEqual(cmds, [f"rm -f {lr.LIVE}", f"start {lr.PROD}"])
        self.assertTrue(r.abort.is_set())
        with self.assertRaises(lr.Aborted):
            r.check_abort()

    def test_watchdog_thread_aborts_within_interval(self):
        r, h = self.armed(mem_gb=5.0)
        r.interval = 0.05
        r.start_watchdog()
        self.assertTrue(r.abort.wait(5))
        r.stop_watchdog()
        self.assertIn(f"start {lr.PROD}", docker_cmds(h))
        self.assertIn("MemAvailable", r.abort_reason)


class NeedleTests(unittest.TestCase):
    def test_128k_three_needles_reuse_cache(self):
        c = FakeClient()
        out = lr.needle_block(c, "27b", 600.0, FILLER, lambda *_: None, sleep=lambda s: None)
        self.assertEqual(out["mode"], "128k")
        self.assertEqual(out["needles"], 3)
        self.assertEqual(out["recall"], 1.0)
        self.assertEqual([q["depth"] for q in out["questions"]], [0.25, 0.5, 0.75])
        self.assertAlmostEqual(out["prompt_tokens"] / lr.NEEDLE_TARGET, 1.0, delta=0.03)
        self.assertEqual(c.calls[0][1], 600.0)         # cold prefill cap applies to the first question
        self.assertGreater(out["questions"][1]["cached_tokens"], 100000)
        self.assertTrue(out["decode_long"]["valid"])
        self.assertEqual(len({n for n, _, _ in c.calls[:3]}), 1)       # same prompt prefix and length, only the vault differs

    def test_cap_for_flashnext(self):
        c = FakeClient()
        lr.needle_block(c, "flashnext", lr.CAPS_S["flashnext"], FILLER, lambda *_: None, sleep=lambda s: None)
        self.assertEqual(c.calls[0][1], 1000.0)

    def test_timeout_means_not_measured_no_fallback(self):
        c = FakeClient(timeout_big=True)
        out = lr.needle_block(c, "27b", 600.0, FILLER, lambda *_: None, sleep=lambda s: None)
        self.assertIn("128K not measured in window", out["skipped"])
        self.assertIn("TimeoutError", out["skipped"])
        self.assertTrue(all(n > 200_000 for n, _, _ in c.calls))        # no 32K request: that needle already ran

    def test_small_ctx_not_measured(self):
        out = lr.needle_block(FakeClient(n_ctx=34816), "27b", 600.0, FILLER, lambda *_: None, sleep=lambda s: None)
        self.assertIn("not measured in window", out["skipped"])
        self.assertIn("too small", out["skipped"])

    def test_stop_at_caps_first_question(self):
        c = FakeClient()
        out = lr.needle_block(c, "27b", 600.0, FILLER, lambda *_: None, sleep=lambda s: None, now=lambda: 1000.0, stop_at=1300.0)
        self.assertEqual(c.calls[0][1], 300.0)
        self.assertEqual(out["recall"], 1.0)
        out = lr.needle_block(FakeClient(), "27b", 600.0, FILLER, lambda *_: None, sleep=lambda s: None, now=lambda: 1000.0, stop_at=1030.0)
        self.assertIn("not measured in window", out["skipped"])

    def test_flashnext_60k_block(self):
        c = FakeClient(n_ctx=65536)
        out = lr.needle_block(c, "flashnext", 1000.0, FILLER, lambda *_: None, sleep=lambda s: None,
                              target=lr.NEEDLE_TARGETS["flashnext"], ctx_label=lr.NEEDLE_CTX_LABEL["flashnext"])
        self.assertEqual(out["mode"], "60k")
        self.assertEqual(out["recall"], 1.0)
        self.assertAlmostEqual(out["prompt_tokens"] / 60000, 1.0, delta=0.03)

    def test_small_needle(self):
        out = lr.needle_small(FakeClient(), FILLER, lambda *_: None)
        self.assertEqual((out["ctx"], out["needles"], out["recall"]), (32768, 1, 1.0))

    def test_wrong_answers_count_as_miss(self):
        out = lr.needle_block(FakeClient(wrong=True), "27b", 600.0, FILLER, lambda *_: None, sleep=lambda s: None)
        self.assertEqual(out["recall"], 0.0)

    def test_abort_during_block_is_not_a_fallback(self):
        c = FakeClient(timeout_big=True)
        with self.assertRaises(lr.Aborted):
            lr.needle_block(c, "27b", 600.0, FILLER, lambda *_: None, sleep=lambda s: None, aborted=lambda: True)


class AllTests(unittest.TestCase):
    def touched(self, h):
        """Names of every container any docker command touched (stop/start/rm/run)."""
        out = set()
        for c in docker_cmds(h):
            p = c.split()
            if p[0] in ("stop", "start", "rm"):
                out |= {x for x in p[1:] if x.startswith(("noevia-", "ae-"))}
        return out

    def test_happy_path_restores(self):
        h = FakeHost()
        r = make_runner(h)
        rc = r.all()
        log = open(r.log_path).read()
        self.assertEqual(rc, 0, log)
        for step in ("preflight", "stop-prod", "run-27b", "run-flashnext", "restore"):
            self.assertIn(f"VERDICT {step}: PASS", log)
        self.assertTrue(h.prod_running)
        self.assertFalse(h.live_exists)
        self.assertEqual(self.touched(h), {lr.PROD, lr.LIVE})
        runs = [c for c in h.cmds if c[:2] == ["docker", "run"]]
        self.assertEqual(len(runs), 2)
        self.assertIn("--memory=50g", runs[1])
        self.assertTrue(any("prewarm" in " ".join(c) for c in h.cmds))        # Flash-Next prewarm ran
        self.assertLess(next(i for i, c in enumerate(h.cmds) if "prewarm" in " ".join(c)),
                        next(i for i, c in enumerate(h.cmds) if c[:2] == ["docker", "run"] and "--memory=50g" in c))
        self.assertIn("EVIDENCE restore", log)

    def test_preflight_failure_never_touches_production(self):
        h = FakeHost()
        h.mem_gb = 10
        r = make_runner(h)
        self.assertEqual(r.all(), 1)
        self.assertNotIn(f"stop {lr.PROD}", docker_cmds(h))
        self.assertNotIn(f"start {lr.PROD}", docker_cmds(h))

    def test_keyboard_interrupt_restores_in_finally(self):
        h = FakeHost()

        def boom(c, model, log):
            raise KeyboardInterrupt("ctrl-c")
        r = make_runner(h, checks_fn=boom)
        with self.assertRaises(KeyboardInterrupt):
            r.all()
        self.assertTrue(h.prod_running)
        self.assertFalse(h.live_exists)
        self.assertIn("VERDICT restore: PASS", open(r.log_path).read())

    def test_unexpected_exception_restores(self):
        h = FakeHost()

        def boom(c, model, log):
            raise SystemExit(15)       # what a SIGTERM handler would do
        r = make_runner(h, checks_fn=boom)
        with self.assertRaises(SystemExit):
            r.all()
        self.assertTrue(h.prod_running)

    def test_check_failure_continues_to_next_model(self):
        h = FakeHost()
        n = {"i": 0}

        def flaky(c, model, log):
            n["i"] += 1
            if n["i"] == 1:
                raise ValueError("chat exploded")
            return checks_ok(c, model, log)
        r = make_runner(h, checks_fn=flaky)
        self.assertEqual(r.all(), 1)
        log = open(r.log_path).read()
        self.assertIn("VERDICT run-27b: FAIL", log)
        self.assertIn("VERDICT run-flashnext: PASS", log)
        self.assertTrue(h.prod_running)
        self.assertFalse(h.live_exists)

    def test_watchdog_abort_mid_run_restores_and_exits_2(self):
        h = FakeHost()

        def kill_prod_side(c, model, log):
            h.mem_gb = 5.0
            r.watchdog_check_and_abort()
            return checks_ok(c, model, log)
        r = make_runner(h, checks_fn=kill_prod_side)
        r.watchdog_check_and_abort = lambda: r.abort_restore(r.watchdog_check())
        rc = r.all()
        log = open(r.log_path).read()
        self.assertEqual(rc, 2)
        self.assertIn("ABORT: MemAvailable", log)
        self.assertNotIn("VERDICT run-flashnext", log)
        self.assertTrue(h.prod_running)
        self.assertFalse(h.live_exists)
        self.assertEqual(len([c for c in h.cmds if c[:2] == ["docker", "run"]]), 1)    # no second model after the abort

    def test_128k_skipped_when_slot_too_short(self):
        h = FakeHost("2026-11-14T10:00:00")
        h.t = h.t.replace(hour=11, minute=3)          # 27B slot ends 11:15: 12 min left, cap 600 s + 240 s margin
        r = make_runner(h, ignore_window=False)
        h.prod_running = False
        fz = lr.load_frozen(EXAMPLE, h)
        r.prod_stop_attempted = True
        r.run_model("27b", fz)
        log = open(r.log_path).read()
        self.assertIn("128K not measured in window", log)
        self.assertIn("32K needle: ok", log)           # the 32K needle still ran first

    def test_27b_unhealthy_retries_once_at_34816(self):
        h = FakeHost("2026-11-14T10:05:00")
        h.prod_running = False
        h.healthy_only_with = "-c 34816"
        r = make_runner(h)
        r.prod_stop_attempted = True
        self.assertEqual(r.run_model("27b", lr.load_frozen(EXAMPLE, h)), 0, open(r.log_path).read())
        runs = [c for c in h.cmds if c[:2] == ["docker", "run"]]
        self.assertEqual(len(runs), 2)
        self.assertIn("34816", runs[1])
        self.assertNotIn("34816", runs[0])
        log = open(r.log_path).read()
        self.assertIn("retrying once at -c 34816", log)
        self.assertIn("not measured in window", log)        # -c 34816 < 130K: long block skipped, 32K needle still ran

    def test_27b_exits_during_startup_retries_then_gives_up_without_abort(self):
        h = FakeHost()
        h.live_dies = True
        r = make_runner(h)
        self.assertEqual(r.all(), 1)
        log = open(r.log_path).read()
        self.assertNotIn("ABORT", log)
        self.assertEqual(len([c for c in h.cmds if c[:2] == ["docker", "run"]]), 3)   # 27B x2, Flash-Next x1 (no retry)
        self.assertTrue(h.prod_running)
        self.assertFalse(h.live_exists)

    def test_flashnext_waits_for_memory_then_skips(self):
        h = FakeHost("2026-11-14T11:30:00")
        h.prod_running = False
        h.mem_gb = 30.0
        r = make_runner(h)
        t0 = h.t
        self.assertEqual(r.run_model("flashnext", lr.load_frozen(EXAMPLE, h)), 1)
        self.assertGreaterEqual((h.t - t0).total_seconds(), lr.FN_MEM_WAIT_S)
        self.assertLess((h.t - t0).total_seconds(), lr.FN_MEM_WAIT_S + 30)
        self.assertEqual([c for c in docker_cmds(h) if c.startswith("run")], [])
        self.assertFalse(any("prewarm" in " ".join(c) for c in h.cmds))

    def test_flashnext_skipped_when_27b_overran_1140(self):
        h = FakeHost("2026-11-14T11:41:00")
        h.prod_running = False
        r = make_runner(h)
        r.prod_stop_attempted = True
        r.armed = True
        self.assertEqual(r._all_inner_models(lr.load_frozen(EXAMPLE, h), skip_27b=True), 1)
        self.assertIn("27B block overran", open(r.log_path).read())
        self.assertEqual([c for c in docker_cmds(h) if c.startswith("run")], [])

    def test_end_report_has_ledger_line(self):
        h = FakeHost()
        r = make_runner(h)
        self.assertEqual(r.all(), 0)
        rep = open(os.path.join(r.state_dir, "report.txt")).read()
        self.assertIn("LEDGER: 2026-11-14 live test | image autoengine-llama:51da580-live | 27b tg4k 27.0/acc n/a", rep)
        self.assertIn("prod restored 12:40Z", rep)          # owner-chat hold ran to the Flash-Next slot end
        self.assertEqual(len([ln for ln in rep.splitlines() if ln[:2] in ("1.", "2.", "3.", "4.", "5.")]), 5)

    def test_model_slot_start_guard(self):
        h = FakeHost("2026-11-14T12:35:00")           # Flash-Next slot ends 12:40
        h.prod_running = False
        r = make_runner(h)
        rc = r.run_model("flashnext", lr.load_frozen(EXAMPLE, h))
        self.assertEqual(rc, 1)
        self.assertEqual([c for c in docker_cmds(h) if c.startswith("run")], [])

    def test_run_refuses_while_production_runs(self):
        h = FakeHost("2026-11-14T10:05:00")
        r = make_runner(h)
        self.assertEqual(r.run_model("27b", lr.load_frozen(EXAMPLE, h)), 1)
        self.assertEqual([c for c in docker_cmds(h) if c.startswith("run")], [])


class RestoreTests(unittest.TestCase):
    def stopped(self):
        h = FakeHost("2026-11-14T09:58:00")
        r = make_runner(h)
        self.assertEqual(r.stop_prod(), 0)
        return r, h

    def test_restore_ok_and_idempotent(self):
        r, h = self.stopped()
        h.live_exists = h.live_running = True
        self.assertEqual(r.restore(), 0)
        self.assertTrue(h.prod_running)
        self.assertFalse(h.live_exists)
        n = len([c for c in docker_cmds(h) if c == f"start {lr.PROD}"])
        self.assertEqual(r.restore(), 0)
        self.assertEqual(len([c for c in docker_cmds(h) if c == f"start {lr.PROD}"]), n)    # running: no second start

    def test_device_mapping_change_fails(self):
        r, h = self.stopped()
        orig = h.docker

        def changed(a):
            if a[0] == "start":
                h.prod_devs = DEV[:1]
            return orig(a)
        h.docker = changed
        self.assertEqual(r.restore(), 1)
        self.assertIn("devices changed", open(r.log_path).read())

    def test_memory_limit_change_fails(self):
        r, h = self.stopped()
        orig = h.docker

        def changed(a):
            if a[0] == "start":
                h.prod_mem = "0"
            return orig(a)
        h.docker = changed
        self.assertEqual(r.restore(), 1)
        self.assertIn("memory changed", open(r.log_path).read())

    def test_unhealthy_is_bounded_and_fails(self):
        r, h = self.stopped()
        h.prod_health = "starting"
        t0 = h.t
        self.assertEqual(r.restore(), 1)
        self.assertLessEqual((h.t - t0).total_seconds(), 330)
        self.assertIn("not healthy", open(r.log_path).read())

    def test_router_not_answering_fails(self):
        r, h = self.stopped()
        h.http[lr.ROUTER_MODELS] = (0, "refused")
        self.assertEqual(r.restore(), 1)

    def test_start_failure_reported(self):
        r, h = self.stopped()
        h.fail = {"docker start"}
        h.prod_health = "unhealthy"
        self.assertEqual(r.restore(), 1)


if __name__ == "__main__":
    unittest.main()


class ReviewFixTests(unittest.TestCase):
    """b50-opus-live review fixes: journal regex, uninterruptible restore, abort races, 10:00Z start, chat hold,
    prewarm from frozen.json, GPU0 user check without docker exec."""

    def test_gpu_err_regex(self):
        bad = ["xe 0000:04:00.0: [drm] Tile0: GT0: Engine reset: engine_class=ccs, logical_mask: 0x1, guc_id=2",
               "xe 0000:08:00.0: [drm] Tile0: GT0: Engine memory CAT error [18]: class=bcs",
               "xe 0000:04:00.0: [drm] *ERROR* GT0: timed out waiting for GuC", "xe 0000:04:00.0: [drm] GT0: device wedged"]
        ok = ["xe 0000:04:00.0: vgaarb: VGA decodes changed: olddecodes=io+mem,decodes=none:owns=none",
              "xe 0000:04:00.0: [drm] Using GuC firmware from xe/bmg_guc_70.bin version 70.44.1",
              "audit: type=1400 apparmor=ALLOWED operation=open error=-13 name=/tmp/x"]
        for ln in bad:
            self.assertTrue(lr.GPU_ERR.search(ln), ln)
        for ln in ok:
            self.assertFalse(lr.GPU_ERR.search(ln), ln)

    def test_journal_query_is_utc_and_incremental(self):
        h = FakeHost("2026-11-14T10:30:00")
        h.prod_running = False
        r = make_runner(h)
        r.arm()
        r.watchdog_check()
        h.sleep(60)
        r.watchdog_check()
        js = [c for c in h.cmds if c[0] == "journalctl"]
        self.assertEqual(js[0][-1], "2026-11-14 10:30:00 UTC")
        self.assertEqual(js[1][-1], "2026-11-14 10:29:55 UTC")      # moved forward, 5 s overlap
        h.journal = "xe 0000:04:00.0: [drm] Tile0: GT0: Engine reset: engine_class=ccs\n"
        self.assertIn("Engine reset", r.watchdog_check())

    def test_restore_ignores_signals_and_puts_handlers_back(self):
        import signal
        h = FakeHost("2026-11-14T12:40:00")
        h.prod_running = False
        r = make_runner(h)
        seen = []
        orig = h.run
        h.run = lambda argv, timeout=60: (seen.append(signal.getsignal(signal.SIGTERM)), orig(argv, timeout))[1]
        before = signal.getsignal(signal.SIGTERM)
        self.assertEqual(r.restore(), 0)
        self.assertTrue(seen and all(x == signal.SIG_IGN for x in seen))
        self.assertEqual(signal.getsignal(signal.SIGTERM), before)
        self.assertTrue(h.prod_running)

    def test_no_docker_run_after_abort(self):
        h = FakeHost("2026-11-14T10:05:00")
        h.prod_running = False
        r = make_runner(h)
        r.abort.set()
        r.abort_reason = "test"
        with self.assertRaises(lr.Aborted):
            r.launch_healthy("27b", lr.load_frozen(EXAMPLE, h), {})
        self.assertEqual(r.run_model("27b", lr.load_frozen(EXAMPLE, h)), 1)
        self.assertEqual([c for c in docker_cmds(h) if c.startswith("run")], [])

    def test_abort_during_27b_stops_before_flashnext(self):
        h = FakeHost("2026-11-14T10:05:00")
        h.prod_running = False
        r = make_runner(h)
        r.prod_stop_attempted = True
        r.armed = True

        def checks_abort(c, model, log):
            r.abort_restore("ae-live exited unexpectedly")
            return checks_ok(c, model, log)
        r.checks_fn = checks_abort
        with self.assertRaises(lr.Aborted):
            r._all_inner_models(lr.load_frozen(EXAMPLE, h))
        runs = [c for c in docker_cmds(h) if c.startswith("run")]
        self.assertEqual(len(runs), 1)                              # the 27B only; Flash-Next never launched
        self.assertFalse(any("prewarm" in " ".join(c) for c in h.cmds))

    def test_waits_for_window_start(self):
        h = FakeHost("2026-11-14T09:56:00")
        h.prod_running = False
        r = make_runner(h, hold=False)
        times = []
        orig = h.run
        h.run = lambda argv, timeout=60: (times.append(h.t) if argv[:2] == ["docker", "run"] else None, orig(argv, timeout))[1]
        self.assertEqual(r.run_model("27b", lr.load_frozen(EXAMPLE, h)), 0, open(r.log_path).read())
        self.assertGreaterEqual(times[0].strftime("%H:%M"), "10:00")

    def test_refuses_long_before_window_start(self):
        h = FakeHost("2026-11-14T09:40:00")
        h.prod_running = False
        r = make_runner(h)
        self.assertEqual(r.run_model("27b", lr.load_frozen(EXAMPLE, h)), 1)
        self.assertEqual([c for c in docker_cmds(h) if c.startswith("run")], [])

    def test_hold_until_slot_end_and_next_flag(self):
        h = FakeHost("2026-11-14T10:05:00")
        h.prod_running = False
        r = make_runner(h)
        self.assertEqual(r.run_model("27b", lr.load_frozen(EXAMPLE, h)), 0)
        log = open(r.log_path).read()
        self.assertIn("READY FOR CHAT: 27b on ae-live until 11:15Z", log)
        stop = next(i for i, c in enumerate(log.splitlines()) if f"docker stop -t 30 {lr.LIVE}" in c)
        self.assertTrue(log.splitlines()[stop].startswith("2026-11-14T11:15"))
        h2 = FakeHost("2026-11-14T10:05:00")
        h2.prod_running = False
        r2 = make_runner(h2)
        h2.files.add(r2.next_flag)
        self.assertEqual(r2.run_model("27b", lr.load_frozen(EXAMPLE, h2)), 0)
        self.assertIn("hold ended early", open(r2.log_path).read())
        self.assertLess(h2.t.strftime("%H:%M"), "10:30")

    def test_abort_during_hold(self):
        h = FakeHost("2026-11-14T10:05:00")
        h.prod_running = False
        r = make_runner(h)
        orig = h.sleep

        def sleep(s):
            orig(s)
            if h.t.strftime("%H:%M") >= "10:40" and not r.abort.is_set() and r.expect_live:
                r.abort_restore("MemAvailable 12.0 GB < 18.0")
        h.sleep = sleep
        with self.assertRaises(lr.Aborted):
            r.run_model("27b", lr.load_frozen(EXAMPLE, h))
        self.assertTrue(h.prod_running)
        self.assertFalse(h.live_exists)

    def test_ignore_window_or_no_hold_skips_hold(self):
        for kw in (dict(ignore_window=True), dict(hold=False)):
            with self.subTest(kw):
                h = FakeHost("2026-11-14T10:05:00")
                h.prod_running = False
                r = make_runner(h, **kw)
                self.assertEqual(r.run_model("27b", lr.load_frozen(EXAMPLE, h)), 0)
                self.assertNotIn("READY FOR CHAT", open(r.log_path).read())

    def test_prewarm_uses_frozen_gguf_and_ncm(self):
        fz = lr.load_frozen(EXAMPLE, FakeHost())
        m = json.loads(json.dumps(fz["models"]["flashnext"]))
        fl = m["flags"]
        fl[fl.index("--n-cpu-moe") + 1] = "34"
        pre = lr.prewarm_for(["cachectl", "prewarm", "--gguf", "/old.gguf", "--rank", "r.tsv", "--n-cpu-moe", "42"], m)
        self.assertEqual(pre[pre.index("--n-cpu-moe") + 1], "34")
        self.assertEqual(pre[pre.index("--gguf") + 1], f"{lr.MODELS_DIR}/{m['gguf']}")
        self.assertEqual(pre[pre.index("--rank") + 1], "r.tsv")

    def test_gpu_pages_dropped_after_each_model_exits(self):
        h = FakeHost()
        r = make_runner(h)
        self.assertEqual(r.all(), 0, open(r.log_path).read())
        fz = lr.load_frozen(EXAMPLE, h)
        drops = [c for c in h.cmds if len(c) > 1 and c[1] == "drop"]
        self.assertEqual(len(drops), 2)
        for c, model in zip(drops, ("27b", "flashnext")):
            m = fz["models"][model]
            self.assertEqual(c[c.index("--gguf") + 1], f"{lr.MODELS_DIR}/{m['gguf']}")
            self.assertEqual(c[c.index("--class") + 1], "dense,gpu_experts")    # never the CPU experts
            fl = m["flags"]
            ncm = fl[fl.index("--n-cpu-moe") + 1] if "--n-cpu-moe" in fl else "0"
            self.assertEqual(c[c.index("--n-cpu-moe") + 1], ncm)
        # each drop comes after that model's container was removed
        rms = [i for i, c in enumerate(h.cmds) if c[:3] == ["docker", "rm", "-f"]]
        for c in drops:
            self.assertTrue(any(i < h.cmds.index(c) for i in rms))

    def test_preflight_fails_on_leftover_gpu_container(self):
        h = FakeHost()
        h.extra_gpu = ["ae-run"]
        r = make_runner(h)
        self.assertEqual(r.preflight(), 1)
        self.assertIn("ae-run", open(r.log_path).read())

    def test_stop_prod_gpu_container_and_no_exec(self):
        h = FakeHost()
        h.extra_gpu = ["ae-run"]
        r = make_runner(h)
        self.assertEqual(r.stop_prod(), 1)
        self.assertIn("container ae-run", open(r.log_path).read())
        self.assertFalse([c for c in docker_cmds(h) if c.startswith("exec")])

    def test_stop_prod_waits_for_gpu0_idle(self):
        h = FakeHost()
        seq = iter(["gt-c0"] * 6 + ["gt-c6"] * 100)
        h.read = lambda p, _o=h.read: (next(seq) + "\n") if p.endswith("idle_status") else _o(p)
        self.assertEqual(make_runner(h).stop_prod(), 0)
        h2 = FakeHost()
        h2.idle = "gt-c0"
        r2 = make_runner(h2)
        self.assertEqual(r2.stop_prod(), 1)
        self.assertIn("not idle 60 s", open(r2.log_path).read())


class FableReviewTests(unittest.TestCase):
    """Fable review of 55fd94a: F1 log can't raise, F2 standalone stop-prod restores on interrupt, F3 signals ignored in
    the finally, F4 locked check-then-run with a fresh production check, F5 preflight proves the two probes."""

    def test_f1_print_eio_still_restores(self):
        from unittest import mock
        h = FakeHost("2026-11-14T10:30:00")
        h.prod_running = False
        r = make_runner(h)
        with mock.patch("builtins.print", side_effect=OSError(5, "Input/output error")):
            r.abort_restore("ae-live exited unexpectedly")
            self.assertTrue(h.prod_running)
            h.prod_running = False
            self.assertEqual(r.restore(), 0)
        self.assertTrue(h.prod_running)

    def test_f2_standalone_stop_prod_interrupted_restores(self):
        import signal
        h = FakeHost("2026-11-14T09:56:00")
        orig = h.docker

        def docker(a):
            if a[:2] == ["stop", lr.PROD]:
                h.prod_running = False
                raise KeyboardInterrupt("ctrl-c during docker stop")
            return orig(a)
        h.docker = docker
        saved = {sg: signal.getsignal(sg) for sg in (signal.SIGTERM, signal.SIGHUP)}
        try:
            d = tempfile.mkdtemp(prefix="liverun-main-")
            rc = lr.main(["stop-prod", "--state-dir", d, "--frozen", EXAMPLE], host=h)
        finally:
            for sg, hd in saved.items():
                signal.signal(sg, hd)
        self.assertEqual(rc, 2)
        self.assertTrue(h.prod_running)
        self.assertIn(f"start {lr.PROD}", docker_cmds(h))

    def test_f3_all_finally_restores_with_signals_ignored(self):
        import signal
        h = FakeHost()
        r = make_runner(h)
        seen = []
        orig_stop = r.stop_watchdog
        r.stop_watchdog = lambda: (seen.append(signal.getsignal(signal.SIGINT)), orig_stop())[1]
        r.checks_fn = lambda c, m, log: (_ for _ in ()).throw(KeyboardInterrupt("ctrl-c"))
        with self.assertRaises(KeyboardInterrupt):
            r.all()
        self.assertEqual(seen, [signal.SIG_IGN])
        self.assertTrue(h.prod_running)

    def test_f4_production_started_before_docker_run(self):
        h = FakeHost("2026-11-14T11:20:00")
        h.prod_running = False
        orig = h.run

        def run(argv, timeout=60):
            if "prewarm" in argv:
                h.prod_running = True       # someone ran docker start during the prewarm
            return orig(argv, timeout)
        h.run = run
        r = make_runner(h, hold=False)
        with self.assertRaises(lr.Aborted):
            r.run_model("flashnext", lr.load_frozen(EXAMPLE, h))
        self.assertEqual([c for c in docker_cmds(h) if c.startswith("run")], [])
        self.assertIn("right before docker run", r.abort_reason)
        self.assertEqual(h.killed, 1)                                     # the overlapped prewarm is stopped

    def test_prewarm_overlaps_the_container_start(self):
        """council r1 item 3: prewarm starts before docker run, its residency record is taken after it (joined)."""
        h = FakeHost("2026-11-14T11:20:00")
        h.prod_running = False
        r = make_runner(h, hold=False)
        r.run_model("flashnext", lr.load_frozen(EXAMPLE, h))
        cmds = [" ".join(c) for c in h.cmds]
        i_pre = next(i for i, c in enumerate(cmds) if " prewarm " in c)
        i_run = next(i for i, c in enumerate(cmds) if c.startswith("docker run"))
        i_res = next(i for i, c in enumerate(cmds) if " residency " in c)
        self.assertLess(i_pre, i_run)
        self.assertLess(i_run, i_res)
        self.assertIn("--threads", h.cmds[i_pre])

    def test_preload_starts_with_the_container(self):
        """council r2 item 4, AE_PRELOAD=1: Flash-Next runs preload then prewarm in one job started before docker run;
        the 27B runs preload alone; off by default."""
        os.environ["AE_PRELOAD"] = "1"
        try:
            for model, at in (("flashnext", "2026-11-14T11:20:00"), ("27b", "2026-11-14T10:05:00")):
                with self.subTest(model):
                    h = FakeHost(at)
                    h.prod_running = False
                    r = make_runner(h, hold=False)
                    r.run_model(model, lr.load_frozen(EXAMPLE, h))
                    cmds = [" ".join(c) for c in h.cmds]
                    i_pre = next(i for i, c in enumerate(cmds) if " preload " in c)
                    i_run = next(i for i, c in enumerate(cmds) if c.startswith("docker run"))
                    self.assertLess(i_pre, i_run)
                    c = cmds[i_pre]
                    if model == "flashnext":
                        self.assertEqual(h.cmds[i_pre][:2], ["bash", "-c"])
                        self.assertLess(c.index(" preload "), c.index(" prewarm "))
                        self.assertIn("--n-cpu-moe 42", c)
                        self.assertIn("--draft /srv/noevia-models/candidates/", c)
                    else:
                        self.assertNotIn(" prewarm ", c)
                        self.assertIn("--n-cpu-moe 0", c)
                        self.assertNotIn("--draft", c)
        finally:
            del os.environ["AE_PRELOAD"]
        h = FakeHost("2026-11-14T10:05:00")
        h.prod_running = False
        make_runner(h, hold=False).run_model("27b", lr.load_frozen(EXAMPLE, h))
        self.assertTrue(any(c[:2] == ["docker", "run"] for c in h.cmds))
        self.assertFalse(any(" preload " in " ".join(c) for c in h.cmds))

    def test_preload_for(self):
        m = {"gguf": "a/m.gguf", "flags": ["-ncmoe", "34", "-md", "/m/b/mtp.gguf"]}
        self.assertEqual(lr.preload_for("cc", m), ["cc", "preload", "--gguf", "/srv/noevia-models/a/m.gguf", "--n-cpu-moe",
                                                   "34", "--threads", "8", "--draft", "/srv/noevia-models/b/mtp.gguf",
                                                   "--no-repack"])

    def test_f5_preflight_proves_probes(self):
        for fail, needle in (({"journalctl -k -n 1"}, "journalctl -k is not readable"),
                             ({"docker inspect -f {{.State.Health.Status}}"}, "health status unreadable")):
            with self.subTest(needle):
                h = FakeHost()
                h.fail = fail
                r = make_runner(h)
                self.assertEqual(r.preflight(), 1)
                self.assertIn(needle, open(r.log_path).read())
