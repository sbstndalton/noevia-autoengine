#!/usr/bin/env python3
"""Live-test orchestrator (b50-sonnet-live2, li70/li71): stop production, run both models as `ae-live`, restore.

  python3 tools/live_run.py preflight | stop-prod | run-27b | run-flashnext | restore | all   [--frozen PATH]

Every step appends to state/live/<date>/run.log and prints one VERDICT line (exit 0 pass, 1 failed, 2 aborted).
Run `all` inside a screen: SIGTERM/SIGHUP/Ctrl-C all end in the restore step. What it will do to production:
`docker stop noevia-inference-llama-1` (never rm/compose/restart of anything else), `docker start` of the same container
on restore or abort. Test container: `ae-live` on 127.0.0.1:18300, built from state/live/frozen.json (schema in
research/LIVE-TEST-RUNBOOK.md section 0a; example tools/live_plans/frozen.example.json).

Watchdog (every 60 s while a step runs after production was stopped) aborts = `docker rm -f ae-live` then
`docker start noevia-inference-llama-1` when: production is running again, new xe/drm/GPU kernel errors, MemAvailable <
18 GB, ae-live exited/OOM-killed, 2 consecutive failed health checks, or the clock passes 12:45Z.
After each model's checks ae-live stays up for the owner's chat until 11:15Z (27B) / 12:40Z (Flash-Next) or until
`touch state/live/<date>/NEXT`; --no-hold skips that. ae-live is never started before 10:00Z.
All host access goes through the Host class so tests inject fakes (tests/test_live_run.py never calls real docker).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ae import bench                                         # noqa: E402  (ready_log_s)
sys.path.insert(0, os.path.join(ROOT, "tools"))

PROD = "noevia-inference-llama-1"
LIVE = "ae-live"
PORT = 18300
BASE = f"http://127.0.0.1:{PORT}"
ROUTER_MODELS = "http://10.69.0.133:18000/models"
MODELS_DIR = "/srv/noevia-models"
SLOT_DISK = os.path.expanduser("~/noevia-work")
EVALS = os.path.expanduser("~/noevia-work/evals")
CARDS = ("renderD128", "renderD129")                 # GPU0, GPU1
MEM_FLOOR_GB = 18.0
DF_FLOOR_GB = 20.0
WATCHDOG_SCREEN = "prod-restore-watchdog"
DEADLINE_HHMM = "12:45"                              # watchdog aborts after this
WINDOW_START = "10:00"                               # no ae-live before this (run-* waits from 09:50Z, refuses earlier)
HOLD_UNTIL = {"27b": "11:15", "flashnext": "12:40"}  # owner chat on ae-live until the slot end (li71 item 6, li75 B)
STOP_EARLIEST_HHMM = "09:55"                         # cross-session hold starts 09:55Z
BAN = ("09:00", "09:30")                             # evalq bans GPU work here
SLOTS = {"27b": ("10:00", "11:15"), "flashnext": ("11:25", "12:40")}
CAPS_S = {"27b": 600.0, "flashnext": 1000.0}         # cold-prefill cap for the long block
NEEDLE_TARGETS = {"27b": 130000, "flashnext": 60000}  # prompt tokens; 27B fit probe: 130,795 fits -c 135168; Flash-Next -c 65536
NEEDLE_CTX_LABEL = {"27b": 131072, "flashnext": 61440}
NEEDLE_TARGET = NEEDLE_TARGETS["27b"]
LONG_BLOCK_STOP = {"27b": "11:00", "flashnext": "12:30"}   # long block is killed here: "128K not measured in window"
SKIP_FLASHNEXT_AFTER = "11:40"                       # 27B block overran: skip Flash-Next
HEALTH_WAIT_S = 600.0                                # li75: not healthy in 10 min -> retry (27B) / skip (Flash-Next)
RETRY_CTX = 34816                                    # 27B retry context
FN_MEM_FLOOR_GB = 44.0                               # Flash-Next pre-check (waits up to FN_MEM_WAIT_S)
FN_MEM_WAIT_S = 300.0
SLOTS_DIR = os.path.expanduser("~/noevia-work/live-slots")
NEEDLE_DEPTHS = (0.25, 0.5, 0.75)
NEEDLE_VAULTS = (11, 23, 58)
FALLBACK_CTX = 32768
BENIGN_LOG = re.compile(r"/health|GET /models|GET /v1/models")
# xe/drm error lines; whole words only ("changed" in the vgaarb probe line is not a hang)
GPU_ERR = re.compile(r"(\bxe \d|\[drm\]|\bdrm\b|i915).*(\*ERROR\*|\b(errors?|hang|hung|reset|fail(ed|ure)?|timeout|timed out|wedged)\b)",
                     re.I)
MODEL_KEYS = {"27b", "flashnext"}


class Aborted(Exception):
    """Watchdog (or a signal) aborted the run; production restore is already under way or follows in finally."""


class FrozenError(ValueError):
    pass


# ------------------------------------------------------------------ host access (injectable)
class Host:
    def run(self, argv: list[str], timeout: float = 60) -> tuple[int, str]:
        try:
            p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
            return p.returncode, (p.stdout or "") + (p.stderr or "")
        except subprocess.TimeoutExpired:
            return 124, f"timeout after {timeout}s: {' '.join(argv)[:80]}"
        except OSError as e:
            return 127, f"{type(e).__name__}: {e}"

    def spawn(self, argv: list[str], timeout: float = 60) -> "_Job":
        """Start a command in the background; `.wait()` gives (rc, output) like run() (timeout counts from here)."""
        return _Job(argv, timeout)

    def now(self) -> dt.datetime:
        return dt.datetime.now(dt.timezone.utc)

    def sleep(self, s: float) -> None:
        time.sleep(s)

    def mem_available_gb(self) -> float | None:
        t = self.read("/proc/meminfo") or ""
        m = re.search(r"^MemAvailable:\s+(\d+) kB", t, re.M)
        return int(m.group(1)) / 1048576 if m else None

    def disk_free_gb(self, path: str) -> float | None:
        try:
            s = os.statvfs(path)
            return s.f_bavail * s.f_frsize / 1024 ** 3
        except OSError:
            return None

    def read(self, path: str) -> str | None:
        try:
            with open(path) as f:
                return f.read()
        except OSError:
            return None

    def readlink(self, path: str) -> str | None:
        try:
            return os.path.realpath(path)
        except OSError:
            return None

    def listdir(self, path: str) -> list[str] | None:
        try:
            return os.listdir(path)
        except OSError:
            return None

    def exists(self, path: str) -> bool:
        return os.path.exists(path)

    def http_get(self, url: str, timeout: float = 10) -> tuple[int, str]:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.status, r.read(4_000_000).decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, ""
        except (urllib.error.URLError, OSError, ValueError) as e:
            return 0, f"{type(e).__name__}: {e}"


class _Job:
    def __init__(self, argv: list[str], timeout: float):
        self.argv, self.t_end, self.err = argv, time.time() + timeout, None
        try:
            self.p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        except OSError as e:
            self.p, self.err = None, f"{type(e).__name__}: {e}"

    def wait(self) -> tuple[int, str]:
        if self.p is None:
            return 127, self.err or ""
        try:
            out, _ = self.p.communicate(timeout=max(1.0, self.t_end - time.time()))
            return self.p.returncode, out or ""
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.communicate()
            return 124, f"timeout: {' '.join(self.argv)[:80]}"

    def kill(self) -> None:
        if self.p is not None and self.p.poll() is None:
            self.p.kill()
            self.p.communicate()


class no_signals:
    """Ignore SIGINT/SIGTERM/SIGHUP inside the block (main thread only; nests), so an interrupt cannot cut a restore short."""
    SIGS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)

    def __enter__(self):
        self.old = {}
        if threading.current_thread() is threading.main_thread():
            for sg in self.SIGS:
                self.old[sg] = signal.signal(sg, signal.SIG_IGN)
        return self

    def __exit__(self, *exc):
        for sg, hd in self.old.items():
            signal.signal(sg, hd)
        return False


def hhmm_today(now: dt.datetime, hhmm: str) -> dt.datetime:
    h, m = map(int, hhmm.split(":"))
    return now.replace(hour=h, minute=m, second=0, microsecond=0)


# ------------------------------------------------------------------ frozen.json
def load_frozen(path: str, host: Host | None = None) -> dict:
    """Parse + validate state/live/frozen.json (schema 1). Raises FrozenError listing every problem."""
    host = host or Host()
    text = host.read(path)
    if text is None:
        raise FrozenError(f"{path} not found")
    try:
        d = json.loads(text)
    except ValueError as e:
        raise FrozenError(f"{path}: invalid JSON: {e}") from e
    bad = []
    if d.get("schema") != 1:
        bad.append("schema must be 1")
    if not isinstance(d.get("image"), str) or not d.get("image"):
        bad.append("image must be a non-empty string (e.g. autoengine-llama:51da580-live)")
    models = d.get("models")
    if not isinstance(models, dict) or not models:
        bad.append("models must be an object keyed 27b / flashnext")
        models = {}
    for k, m in models.items():
        if k not in MODEL_KEYS:
            bad.append(f"models.{k}: unknown model (allowed: {sorted(MODEL_KEYS)})")
            continue
        if not isinstance(m, dict):
            bad.append(f"models.{k}: must be an object")
            continue
        if not isinstance(m.get("gguf"), str) or not m.get("gguf") or m["gguf"].startswith("/"):
            bad.append(f"models.{k}.gguf must be a path relative to {MODELS_DIR}")
        fl = m.get("flags")
        if not isinstance(fl, list) or not fl or not all(isinstance(x, str) for x in fl):
            bad.append(f"models.{k}.flags must be a non-empty list of strings (llama-server args)")
        else:
            for x in fl:
                if x in ("-m", "--model", "--host", "--port", "--alias"):
                    bad.append(f"models.{k}.flags must not contain {x} (live_run sets it)")
            if "-c" not in fl:
                bad.append(f"models.{k}.flags must contain -c (fit probe: -c 135168)")
        env = m.get("env", {})
        if not isinstance(env, dict) or not all(isinstance(a, str) and isinstance(b, str) for a, b in env.items()):
            bad.append(f"models.{k}.env must map strings to strings")
        da = m.get("docker_args", [])
        if not isinstance(da, list) or not all(isinstance(x, str) for x in da):
            bad.append(f"models.{k}.docker_args must be a list of strings")
        else:
            for x in da:
                if x.split("=")[0] in ("--privileged", "--name", "-p", "--publish", "-v", "--volume", "--network", "--device",
                                       "-e", "--env", "--entrypoint"):
                    bad.append(f"models.{k}.docker_args must not contain {x} (live_run sets it; env goes in models.{k}.env)")
        du = m.get("draft_ubatch")
        if du is not None and not (isinstance(du, int) and not isinstance(du, bool) and du > 0):
            bad.append(f"models.{k}.draft_ubatch must be a positive integer or absent (--spec-draft-n-ubatch)")
        mg = m.get("memory_gb")
        if mg is not None and not (isinstance(mg, int) and mg > 0):
            bad.append(f"models.{k}.memory_gb must be a positive integer or null")
    if bad:
        raise FrozenError("; ".join(bad))
    return d


def ctx_of(flags: list[str]) -> int:
    return int(flags[flags.index("-c") + 1])


def with_ctx(flags: list[str], ctx: int) -> list[str]:
    f = list(flags)
    f[f.index("-c") + 1] = str(ctx)
    return f


def build_run_argv(frozen: dict, model: str, gid: str = "993", name: str = LIVE, port: int = PORT,
                   ctx: int | None = None) -> list[str]:
    m = frozen["models"][model]
    flags = with_ctx(m["flags"], ctx) if ctx else list(m["flags"])
    if "--cache-ram" not in flags:
        flags += ["--cache-ram", "2048"]
    if m.get("draft_ubatch") and "--model-draft" in flags and "--spec-draft-n-ubatch" not in flags:
        flags += ["--spec-draft-n-ubatch", str(m["draft_ubatch"])]     # council r5 item 3 (smaller draft-context ubatch)
    a = ["docker", "run", "-d", "--name", name]
    for k, v in sorted((m.get("env") or {}).items()):
        a += ["-e", f"{k}={v}"]
    a += ["--device", "/dev/dri/renderD128", "--device", "/dev/dri/renderD129", "--group-add", gid,
          "-p", f"127.0.0.1:{port}:8080", "-v", f"{MODELS_DIR}:/m:ro"]
    if m.get("memory_gb"):
        a += [f"--memory={m['memory_gb']}g", f"--memory-swap={m['memory_gb']}g"]
    a += list(m.get("docker_args") or [])
    a += ["--entrypoint", "/app/llama-server", frozen["image"], "-m", f"/m/{m['gguf']}"] + flags
    a += ["--host", "0.0.0.0", "--port", "8080", "--alias", "ae-demo"]
    return a


def prewarm_for(argv: list[str], m: dict) -> list[str]:
    """cachectl prewarm/residency argv with --gguf and --n-cpu-moe taken from the frozen model entry (li73: expert
    ranges of the config that actually runs, e.g. ncm 34 if that wins)."""
    a = list(argv)
    vals = {"--gguf": f"{MODELS_DIR}/{m['gguf']}"}
    fl = m.get("flags") or []
    for opt in ("--n-cpu-moe", "-ncmoe"):
        if opt in fl:
            vals["--n-cpu-moe"] = fl[fl.index(opt) + 1]
    for k, v in vals.items():
        if k in a:
            a[a.index(k) + 1] = v
    return a


def preload_for(cachectl: str, m: dict) -> list[str]:
    """council r2 item 4: `cachectl preload` of what this model's load reads (all but the CPU experts and the PLE table,
    then the --model-draft GGUF), started with the container. Needs a cachectl with `preload` (AE_CACHECTL)."""
    fl = m.get("flags") or []
    a = [cachectl, "preload", "--gguf", f"{MODELS_DIR}/{m['gguf']}", "--n-cpu-moe", "0", "--threads", "8"]
    for opt in ("--n-cpu-moe", "-ncmoe"):
        if opt in fl:
            a[a.index("--n-cpu-moe") + 1] = fl[fl.index(opt) + 1]
    for opt in ("--model-draft", "-md"):
        if opt in fl:
            d = fl[fl.index(opt) + 1]
            a += ["--draft", MODELS_DIR + d[2:] if d.startswith("/m/") else d]
    # job 0615: with --n-cpu-moe the CPU experts stay CPU_Mapped (no CPU_REPACK context; the loader never reads them),
    # so reading the repackable ones ahead only delays the GPU bytes. Drop this when a build repacks them again.
    a.append("--no-repack")
    return a


def drop_gpu_pages_argv(cachectl: str, m: dict) -> list[str]:
    """cachectl drop of the GPU-class file pages (dense, gpu_experts) of a model whose container just exited (council r2
    item 2): they were only read to upload the weights, and a 27B session left 17.7 GB of them in the page cache over
    Flash-Next's CPU experts. CPU experts and lookup tables stay cached."""
    return prewarm_for([cachectl, "drop", "--gguf", "", "--n-cpu-moe", "0", "--class", "dense,gpu_experts"], m)


# ------------------------------------------------------------------ needle blocks
def build_haystack(target_tokens: int, depths, vaults, tok_per_sentence: float, filler: list[str]):
    import random
    rng = random.Random(f"b50live2-haystack-{target_tokens}")
    crng = random.Random(f"b50live2-code-{target_tokens}-{len(vaults)}")
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    codes = ["".join(crng.choice(letters) for _ in range(3)) + "-" + str(crng.randint(1000, 9999)) for _ in vaults]
    n = int((target_tokens - 1024 - 40 * len(vaults)) // tok_per_sentence)
    sents = [rng.choice(filler) for _ in range(n)]
    expected = {}
    for depth, v, code in sorted(zip(depths, vaults, codes), reverse=True):
        sents.insert(int(n * depth), f"Vault {v} access code: {code}.")
        expected[v] = (code, depth)
    return "\n".join(sents), expected


def question(vault: int) -> str:
    return (f"\n\nAbove is a long archive of synthetic QA notes. Somewhere in it is the access code for vault {vault}. "
            f"Reply with only that code, exactly as written.")


def recalled(answer: str, code: str) -> bool:
    return bool(re.search(rf"(?<![A-Za-z0-9-]){re.escape(code)}(?![A-Za-z0-9-])", answer))


def fit_haystack(c, target: int, depths, vaults, filler: list[str], tries: int = 4, tol: float = 0.02):
    tps = c.count_tokens(" ".join(filler)) / len(filler)
    for _ in range(tries):
        text, exp = build_haystack(target, depths, vaults, tps, filler)
        got = c.count_tokens(text)
        if abs(got - target) / target <= tol:
            break
        tps *= got / target
    return text, exp, got


def needle_small(c, filler: list[str], log, sleep=time.sleep) -> dict:
    """1 needle @32K (li75 B): runs first for both models; ~10 min at most; the guaranteed long-context result."""
    out: dict = {"mode": "32k", "target_tokens": FALLBACK_CTX, "needles": 1, "ctx": FALLBACK_CTX}
    try:
        text, exp, tokens = fit_haystack(c, FALLBACK_CTX, (0.5,), (23,), filler)
        code, depth = exp[23]
        r = c.stream([{"role": "user", "content": text + question(23)}], 48, 600.0, cache_prompt=True)
        ok = recalled(r["text"], code)
        out.update(prompt_tokens=tokens, recall=1.0 if ok else 0.0, decode_long={"valid": False},
                   questions=[{"vault": 23, "depth": depth, "answer": r["text"][:200], "ok": ok, "ttft_s": r["ttft_s"]}])
        log(f"  32K needle: {'ok' if ok else 'MISS'} ttft {r['ttft_s']:.1f}s")
    except (TimeoutError, OSError, urllib.error.URLError, ValueError, KeyError) as e:
        out.update(recall=0.0, error=f"{type(e).__name__}: {e}")
    return out


def needle_block(c, model: str, cap_s: float, filler: list[str], log, sleep=time.sleep, now=time.time,
                 target: int = NEEDLE_TARGET, ctx_label: int = 131072, aborted=lambda: False,
                 stop_at: float | None = None) -> dict:
    """ONE long haystack (27B ~128K, Flash-Next ~60K) with 3 needles (25/50/75 %): the first question pays the cold prefill
    (capped by cap_s and by stop_at, an epoch time), the next two reuse the prompt cache. Never falls back (the 32K needle
    already ran). Timeout or stop_at while prefilling = "128K not measured in window"."""
    out: dict = {"target_tokens": target, "cap_s": cap_s}
    label = f"{ctx_label // 1024}K"
    try:
        n_ctx = c.n_ctx()
        if target + 512 > n_ctx:
            raise RuntimeError(f"n_ctx {n_ctx} too small for {target}")
        text, exp, tokens = fit_haystack(c, target, NEEDLE_DEPTHS, NEEDLE_VAULTS, filler)
        out.update(mode=label.lower(), prompt_tokens=tokens, needles=3, ctx=ctx_label, questions=[])
        order = sorted(exp)
        t0 = now()
        for i, v in enumerate(order):
            code, depth = exp[v]
            cap = cap_s if i == 0 else 300.0
            if stop_at is not None:
                cap = min(cap, stop_at - now())
                if cap < 60:
                    raise TimeoutError(f"stop time reached before question {i + 1}")
            r = c.stream([{"role": "user", "content": text + question(v)}], 48, cap, cache_prompt=True)
            q = {"vault": v, "depth": depth, "answer": r["text"][:200], "ok": recalled(r["text"], code),
                 "ttft_s": r["ttft_s"], "cached_tokens": (r.get("timings") or {}).get("cache_n"),
                 "prompt_tokens_server": r.get("prompt_tokens")}
            if i == 0:
                q["cold_prefill_s"] = r["ttft_s"]
                out["pp_tps"] = (r["prompt_tokens"] or tokens) / r["ttft_s"] if r["ttft_s"] else None
            out["questions"].append(q)
            log(f"  {label} q{i + 1} vault {v}@{depth:.0%}: {'ok' if q['ok'] else 'MISS'} ttft {q['ttft_s']:.1f}s "
                f"cached {q['cached_tokens']}")
        out["recall"] = sum(q["ok"] for q in out["questions"]) / 3
        out["wall_s"] = now() - t0
        try:     # decode speed at depth: same conversation, >= 128 generated tokens, ignore_eos
            msgs = [{"role": "user", "content": text + question(order[-1])},
                    {"role": "assistant", "content": out["questions"][-1]["answer"]},
                    {"role": "user", "content": "Ignore the archive. Write a long, detailed story about a lighthouse keeper."}]
            dcap = 300.0 if stop_at is None else max(30.0, min(300.0, stop_at - now()))
            d = c.stream(msgs, 192, dcap, cache_prompt=True, ignore_eos=True)
            out["decode_long"] = {"tg": d.get("tg"), "tg_server": d.get("tg_server"),
                                  "completion_tokens": d["completion_tokens"], "valid": (d["completion_tokens"] or 0) >= 64}
        except (TimeoutError, OSError, urllib.error.URLError, ValueError, KeyError) as e:
            out["decode_long"] = {"error": f"{type(e).__name__}: {e}", "valid": False}
        return out
    except Aborted:
        raise
    except (TimeoutError, OSError, urllib.error.URLError, ValueError, KeyError, RuntimeError) as e:
        reason = f"{type(e).__name__}: {e}"
    if aborted():
        raise Aborted(reason)
    sleep(20)       # let the server drop the cancelled request
    return {"skipped": f"{label} not measured in window ({reason})", "target_tokens": target, "cap_s": cap_s}


# ------------------------------------------------------------------ runner
class Runner:
    def __init__(self, host: Host, state_dir: str, frozen_path: str, ignore_window: bool = False,
                 watchdog_interval: float = 60.0, make_client=None, checks_fn=None, filler=None, gid: str | None = None,
                 hold: bool = True):
        self.h = host
        self.state_dir = state_dir
        self.frozen_path = frozen_path
        self.ignore_window = ignore_window
        self.interval = watchdog_interval
        self.make_client = make_client
        self.checks_fn = checks_fn
        self.filler = filler
        self.gid = gid
        self.hold = hold and not ignore_window
        self.next_flag = os.path.join(state_dir, "NEXT")
        self.lock = threading.RLock()
        self.abort = threading.Event()
        self.abort_reason = ""
        self.armed = False
        self.expect_live = False
        self.healthy_once = False
        self.health_fails = 0
        self.arm_iso = ""
        self.journal_since = ""
        self.prod_stop_attempted = False
        self.frozen_models: dict = {}       # frozen.json models of the run in progress (page drop at container exit)
        self.restored = False
        self.restored_at = None
        self._wd: threading.Thread | None = None
        self._wd_stop = threading.Event()
        self.results: dict = {}
        os.makedirs(state_dir, exist_ok=True)
        self.log_path = os.path.join(state_dir, "run.log")

    # ---- logging
    def log(self, msg: str) -> None:
        """Never raises: a dead pty (SIGHUP, EIO on stdout) or a full disk must not skip a restore."""
        line = f"{self.h.now().strftime('%Y-%m-%dT%H:%M:%SZ')} {msg}"
        with self.lock:
            try:
                with open(self.log_path, "a") as f:
                    f.write(line + "\n")
            except OSError:
                pass
        try:
            print(line, flush=True)
        except (OSError, ValueError):
            pass

    def verdict(self, step: str, ok: bool, detail: str = "") -> int:
        self.log(f"VERDICT {step}: {'PASS' if ok else 'FAIL'}{' - ' + detail if detail else ''}")
        return 0 if ok else 1

    def docker(self, *args: str, timeout: float = 60) -> tuple[int, str]:
        rc, out = self.h.run(["docker", *args], timeout)
        self.log(f"$ docker {' '.join(args)[:140]} -> rc {rc}{(' ' + out.strip()[:160].replace(chr(10), ' | ')) if rc else ''}")
        return rc, out

    def save(self, name: str, obj) -> None:
        with open(os.path.join(self.state_dir, name), "w") as f:
            json.dump(obj, f, indent=1, default=str)

    # ---- probes
    def prod_info(self) -> dict | None:
        rc, out = self.h.run(["docker", "inspect", PROD, "--format",
                              "{{json .HostConfig.Devices}}\t{{.HostConfig.Memory}}\t{{.HostConfig.MemorySwap}}\t"
                              "{{.State.StartedAt}}\t{{.State.Running}}"], 30)
        if rc != 0:
            return None
        p = out.strip().split("\t")
        if len(p) != 5:
            return None
        try:
            devs = json.loads(p[0]) or []
        except ValueError:
            return None
        return {"devices": sorted(d.get("PathOnHost", "") for d in devs), "memory": p[1], "memory_swap": p[2],
                "started_at": p[3], "running": p[4].strip() == "true"}

    def prod_running(self) -> bool | None:
        rc, out = self.h.run(["docker", "inspect", "-f", "{{.State.Running}}", PROD], 20)
        return None if rc != 0 else out.strip() == "true"

    def live_state(self) -> dict | None:
        rc, out = self.h.run(["docker", "inspect", "-f", "{{.State.Running}}|{{.State.OOMKilled}}|{{.State.ExitCode}}", LIVE], 20)
        if rc != 0:
            return None
        p = out.strip().split("|")
        return {"running": p[0] == "true", "oom": p[1] == "true", "exit": p[2]}

    def gpu_idle_samples(self, n: int = 6, gap: float = 2.0) -> dict:
        s: dict = {c: [] for c in CARDS}
        for i in range(n):
            for c in CARDS:
                v = self.h.read(f"/sys/class/drm/{c}/device/tile0/gt0/gtidle/idle_status")
                s[c].append((v or "unreadable").strip())
            if i < n - 1:
                self.h.sleep(gap)
        return s

    def kernel_gpu_errors(self, since: str) -> tuple[int | None, list[str]]:
        """(count, first lines) of xe/drm error lines in the kernel journal since `since` (UTC, "%Y-%m-%d %H:%M:%S")."""
        rc, out = self.h.run(["journalctl", "-k", "--no-pager", "-o", "cat", "--since", since + " UTC"], 30)
        if rc != 0:
            return None, []
        hits = [ln for ln in out.splitlines() if GPU_ERR.search(ln)]
        return len(hits), hits[:3]

    def gpu_containers(self, skip: tuple = ()) -> list[str]:
        """Running containers (other than `skip`) with any /dev/dri device mapped (read-only docker ps/inspect)."""
        rc, ps = self.h.run(["docker", "ps", "--format", "{{.Names}}"], 30)
        out = []
        for name in ps.split() if rc == 0 else []:
            if name in skip:
                continue
            rc2, devs = self.h.run(["docker", "inspect", name, "--format", "{{json .HostConfig.Devices}}"], 20)
            if rc2 == 0 and "/dev/dri" in devs:
                out.append(name)
        return out

    def vram_users(self) -> tuple[list[str], int]:
        """(possible GPU0 VRAM users, unreadable /proc entries). li71 asks for "no drm-resident-vram0 > 0 in any noevia
        process"; root containers' fdinfo is not readable from the host (and we never docker exec into noevia-*), so the
        closest safe check is: no running container has /dev/dri mapped, no readable host process holds GPU0 VRAM, and
        (in stop_prod) GPU0 idle_status reaches gt-c6."""
        pdev0 = os.path.basename(self.h.readlink(f"/sys/class/drm/{CARDS[0]}/device") or "")
        users, unread = [], 0
        for pid in self.h.listdir("/proc") or []:
            if not pid.isdigit():
                continue
            fds = self.h.listdir(f"/proc/{pid}/fdinfo")
            if fds is None:
                unread += 1
                continue
            for fd in fds:
                t = self.h.read(f"/proc/{pid}/fdinfo/{fd}") or ""
                if "drm-resident-vram0" not in t:
                    continue
                pdev, vram = None, 0
                for line in t.splitlines():
                    k, _, v = line.partition(":")
                    if k == "drm-pdev":
                        pdev = v.strip()
                    elif k == "drm-resident-vram0":
                        try:
                            vram = int(v.split()[0])
                        except (ValueError, IndexError):
                            pass
                who = f"host pid {pid} ({(self.h.read(f'/proc/{pid}/comm') or '?').strip()})"
                if pdev == pdev0 and vram > 0 and who not in users:
                    users.append(who)
        users += [f"container {n} (has /dev/dri mapped)" for n in self.gpu_containers()]
        return users, unread

    # ---- guards
    def window_problem(self, step: str) -> str | None:
        if self.ignore_window:
            return None
        now = self.h.now()
        if hhmm_today(now, BAN[0]) <= now < hhmm_today(now, BAN[1]):
            return f"{now:%H:%M}Z is inside the {BAN[0]}-{BAN[1]}Z evalq ban"
        if step == "stop-prod" and now < hhmm_today(now, STOP_EARLIEST_HHMM):
            return f"{now:%H:%M}Z is before the {STOP_EARLIEST_HHMM}Z hold start (use --ignore-window only for a drill)"
        if now >= hhmm_today(now, DEADLINE_HHMM):
            return f"{now:%H:%M}Z is past the {DEADLINE_HHMM}Z deadline"
        return None

    # ---- preflight
    def preflight(self) -> int:
        fails: list[str] = []
        warns: list[str] = []
        rc, out = self.docker("ps", "--format", "{{.Names}}|{{.Status}}")
        names = [ln.split("|")[0] for ln in out.splitlines()] if rc == 0 else []
        if rc != 0:
            fails.append(f"docker ps failed: {out.strip()[:100]}")
        for n in names:
            if n in (LIVE, "ae-demo"):
                fails.append(f"container {n} already exists")
        if rc == 0 and PROD not in names:
            fails.append(f"production container {PROD} is not running (start state must be production up)")
        others = self.gpu_containers(skip=(PROD,))
        if others:
            fails.append(f"containers other than production hold /dev/dri (evalq ae-run left over?): {others}")
        try:
            os.makedirs(SLOTS_DIR, exist_ok=True)
        except OSError as e:
            fails.append(f"cannot create {SLOTS_DIR}: {e}")
        if not self.h.exists(os.path.join(EVALS, "queue", "PAUSE")):
            fails.append(f"{EVALS}/queue/PAUSE is missing (queue hold)")
        running = [x for x in (self.h.listdir(os.path.join(EVALS, "running")) or []) if not x.startswith(".")]
        if running:
            fails.append(f"evals/running is not empty: {running[:3]}")
        rc, out = self.h.run(["screen", "-ls"], 20)
        if WATCHDOG_SCREEN not in out:
            fails.append(f"screen {WATCHDOG_SCREEN} not found")
        mem = self.h.mem_available_gb()
        if mem is None or mem < MEM_FLOOR_GB:
            fails.append(f"MemAvailable {mem} GB < {MEM_FLOOR_GB}")
        for label, path in (("models disk", MODELS_DIR), ("slot/work disk", SLOT_DISK)):
            free = self.h.disk_free_gb(path)
            if free is None or free < DF_FLOOR_GB:
                fails.append(f"{label} {path}: {free} GB free < {DF_FLOOR_GB}")
        rc, _ = self.h.run(["journalctl", "-k", "-n", "1", "--no-pager"], 20)
        if rc != 0:
            fails.append("journalctl -k is not readable (the watchdog's GPU-error trigger needs it)")
        rc, out = self.h.run(["docker", "inspect", "-f", "{{.State.Health.Status}}", PROD], 20)
        if rc != 0 or out.strip() not in ("healthy", "starting", "unhealthy"):
            fails.append(f"production health status unreadable ({out.strip()[:80]}); restore could not confirm health")
        rc, out = self.h.run(["ss", "-ltn"], 20)
        if rc != 0:
            fails.append("ss -ltn failed")
        elif re.search(rf":{PORT}\s", out):
            fails.append(f"port {PORT} is in use")
        st, body = self.h.http_get(ROUTER_MODELS, 15)
        try:
            data = json.loads(body)["data"]
            loaded = [m.get("id") for m in data if (m.get("status") or {}).get("value") != "unloaded"]
            if loaded:
                fails.append(f"router {ROUTER_MODELS}: models not unloaded: {loaded[:4]}")
        except (ValueError, KeyError, TypeError):
            fails.append(f"router {ROUTER_MODELS} unreadable (http {st})")
        idle = self.gpu_idle_samples()
        for c, vals in idle.items():
            if sum(1 for v in vals if v == "gt-c6") < 4:
                fails.append(f"{c} gt0 idle_status not gt-c6 (samples {vals})")
        try:
            fz = load_frozen(self.frozen_path, self.h)
            rc, _ = self.h.run(["docker", "image", "inspect", fz["image"], "--format", "{{.Id}}"], 30)
            if rc != 0:
                fails.append(f"frozen image {fz['image']} does not exist")
        except FrozenError as e:
            fails.append(f"frozen.json: {e}")
        info = self.prod_info()
        if info:
            self.save("prod-preflight.json", info)
            self.log(f"production StartedAt {info['started_at']} devices {info['devices']} memory {info['memory']}")
            m = re.match(r"\d{4}-\d\d-\d\dT(\d\d):(\d\d)", info["started_at"])
            if m and (m.group(1), m.group(2)[0]) == ("06", "2"):
                warns.append(f"production StartedAt {info['started_at']} looks like the 06:2x apt-daily restart")
        elif PROD in names:
            fails.append("could not inspect production container")
        rc, logs = self.h.run(["docker", "logs", "--since", "30m", PROD], 60)
        busy = [ln for ln in logs.splitlines() if ln.strip() and not BENIGN_LOG.search(ln)] if rc == 0 else []
        if busy:
            warns.append(f"production log has {len(busy)} non-health lines in the last 30 min (stop-prod waits up to 30 min)")
        for w in warns:
            self.log(f"WARN {w}")
        for f in fails:
            self.log(f"FAIL {f}")
        return self.verdict("preflight", not fails, "; ".join(fails) if fails else f"all checks passed ({len(warns)} warnings)")

    # ---- stop-prod
    def stop_prod(self) -> int:
        bad = self.window_problem("stop-prod")
        if bad:
            return self.verdict("stop-prod", False, bad)
        info = self.prod_info()
        if not info:
            return self.verdict("stop-prod", False, "cannot inspect production container")
        self.save("prod.json", {**info, "recorded": self.h.now().isoformat()})
        self.log(f"recorded device mapping {info['devices']} memory {info['memory']} swap {info['memory_swap']}")
        deadline = self.h.now() + dt.timedelta(minutes=30)
        while True:    # li70 item 1: idle check, wait up to 30 min if busy
            rc, logs = self.h.run(["docker", "logs", "--since", "30m", PROD], 60)
            busy = [ln for ln in logs.splitlines() if ln.strip() and not BENIGN_LOG.search(ln)] if rc == 0 else []
            if not busy:
                break
            rc2, recent = self.h.run(["docker", "logs", "--since", "2m", PROD], 60)
            if not [ln for ln in recent.splitlines() if ln.strip() and not BENIGN_LOG.search(ln)]:
                self.log("production quiet for the last 2 min; proceeding")
                break
            if self.h.now() >= deadline:
                self.log("production still busy after the 30 min wait; proceeding (li70)")
                break
            self.log(f"production busy ({len(busy)} non-health lines in 30 min); waiting")
            self.h.sleep(60)
        self.prod_stop_attempted = True
        rc, _ = self.docker("stop", PROD, timeout=180)
        if rc != 0:
            return self.verdict("stop-prod", False, "docker stop failed")
        if self.prod_running() is not False:
            return self.verdict("stop-prod", False, "production still running after docker stop")
        self.arm()
        users: list[str] = []
        unread, idle = 0, []
        end = self.h.now() + dt.timedelta(seconds=60)      # the driver may need a few seconds to release the context
        while True:
            users, unread = self.vram_users()
            idle = self.gpu_idle_samples(3, 2.0)[CARDS[0]]
            if not users and idle.count("gt-c6") >= 2:
                break
            if self.h.now() >= end:
                break
            self.h.sleep(5)
        if users:
            return self.verdict("stop-prod", False, f"GPU0 still has VRAM users: {users}")
        if idle.count("gt-c6") < 2:
            return self.verdict("stop-prod", False, f"GPU0 not idle 60 s after the stop: {idle}")
        return self.verdict("stop-prod", True, "production stopped; GPU0: no container with /dev/dri, no readable host process with "
                                               f"resident VRAM ({unread} root /proc entries unreadable), idle_status {idle}")

    # ---- watchdog
    def arm(self) -> None:
        self.arm_iso = self.journal_since = self.h.now().strftime("%Y-%m-%d %H:%M:%S")
        self.armed = True

    def watchdog_check(self) -> str | None:
        """One watchdog pass; returns the abort reason or None."""
        if not self.armed:
            return None
        if self.prod_running():
            return "production container is running again"
        nxt = (self.h.now() - dt.timedelta(seconds=5)).strftime("%Y-%m-%d %H:%M:%S")   # 5 s overlap between passes
        n, lines = self.kernel_gpu_errors(self.journal_since)
        if n:
            return f"{n} new xe/drm/GPU kernel error line(s): {' | '.join(lines)[:300]}"
        if n is not None:
            self.journal_since = nxt
        else:
            self.log("WARN watchdog: journalctl -k unreadable this pass")
        mem = self.h.mem_available_gb()
        if mem is not None and mem < MEM_FLOOR_GB:
            return f"MemAvailable {mem:.1f} GB < {MEM_FLOOR_GB}"
        now = self.h.now()
        if now >= hhmm_today(now, DEADLINE_HHMM):
            return f"clock {now:%H:%M}Z passed {DEADLINE_HHMM}Z"
        if self.expect_live:
            st = self.live_state()
            if st is None or not st["running"]:
                return f"{LIVE} exited unexpectedly ({'OOM-killed' if st and st['oom'] else st})"
            if st["oom"]:
                return f"{LIVE} OOM-killed"
            code, _ = self.h.http_get(f"{BASE}/health", 10)
            if code == 200:
                self.healthy_once, self.health_fails = True, 0
            elif self.healthy_once:
                self.health_fails += 1
                if self.health_fails >= 2:
                    return "2 consecutive failed health checks"
        return None

    def abort_restore(self, reason: str) -> None:
        with self.lock:      # held through rm/start: launch_healthy checks + runs under the same lock
            if self.abort.is_set():
                return
            self.abort_reason = reason
            self.abort.set()
            self.log(f"ABORT: {reason}: docker rm -f {LIVE}, docker start {PROD}")
            self.docker("rm", "-f", LIVE, timeout=120)
            self.docker("start", PROD, timeout=120)

    def start_watchdog(self) -> None:
        if self._wd and self._wd.is_alive():
            return
        self._wd_stop.clear()

        def loop():
            while not self._wd_stop.wait(self.interval):
                try:
                    why = self.watchdog_check()
                except Exception as e:  # noqa: BLE001 - a broken probe must not kill the watchdog
                    self.log(f"watchdog probe error {type(e).__name__}: {e}")
                    continue
                if why:
                    self.abort_restore(why)
                    return
        self._wd = threading.Thread(target=loop, daemon=True, name="live-watchdog")
        self._wd.start()

    def stop_watchdog(self) -> None:
        self._wd_stop.set()
        if self._wd:
            self._wd.join(5)

    def check_abort(self) -> None:
        if self.abort.is_set():
            raise Aborted(self.abort_reason)

    # ---- model runs
    def cache_label(self, gguf_rel: str) -> str:
        path = f"{MODELS_DIR}/{gguf_rel}"
        rc, out = self.h.run(["fincore", "-b", "-n", "-o", "RES,SIZE", path], 60)
        try:
            res, size = (int(x) for x in out.split()[:2])
            return "warm cache" if size and res >= 0.9 * size else f"cold cache ({res / max(size, 1):.0%} of the first shard resident)"
        except ValueError:
            return "cold cache (residency unreadable, assumed cold)"

    def wait_healthy(self, limit: float = HEALTH_WAIT_S) -> bool:
        """True when /health answers 200; False on timeout or when ae-live exited during start-up (the caller retries or
        skips; start-up exits are not an abort). Only the watchdog aborts, and only once expect_live is set."""
        # council r5 item 2: /health every 0.25 s (was 5 s, so start-up read up to 5 s late); the container check stays
        # on its 5 s timer. health_s / t_ready_log (the log's "model loaded" time) are kept for the result.
        t0 = self.h.now()
        end = t0 + dt.timedelta(seconds=limit)
        next_state = t0
        self.health_s = self.t_ready_log = None
        while self.h.now() < end:
            self.check_abort()
            if self.h.now() >= next_state:
                st = self.live_state()
                next_state = self.h.now() + dt.timedelta(seconds=5)
                if st is None or not st["running"]:
                    self.log(f"{LIVE} exited during start-up ({'OOM-killed' if st and st['oom'] else st})")
                    rc, logs = self.h.run(["docker", "logs", "--tail", "40", LIVE], 30)
                    self.log("docker logs tail: " + logs.strip()[-1500:].replace("\n", " | "))
                    return False
            code, _ = self.h.http_get(f"{BASE}/health", 10)
            if code == 200:
                self.healthy_once = True
                self.health_s = round((self.h.now() - t0).total_seconds(), 2)
                rc, logs = self.h.run(["docker", "logs", LIVE], 30)
                self.t_ready_log = bench.ready_log_s(logs) if rc == 0 else None
                return True
            self.h.sleep(0.25)
        return False

    def flashnext_mem_wait(self) -> float | None:
        """Wait up to FN_MEM_WAIT_S for MemAvailable >= FN_MEM_FLOOR_GB before the prewarm; None if it never got there."""
        end = self.h.now() + dt.timedelta(seconds=FN_MEM_WAIT_S)
        mem = self.h.mem_available_gb()
        while (mem is None or mem < FN_MEM_FLOOR_GB) and self.h.now() < end:
            self.check_abort()
            self.h.sleep(10)
            mem = self.h.mem_available_gb()
        return mem if mem is not None and mem >= FN_MEM_FLOOR_GB else None

    def launch_healthy(self, model: str, frozen: dict, res: dict) -> bool:
        """docker run + wait for health. 27B: not healthy in 10 min (or exited) -> retry once at -c RETRY_CTX. Flash-Next: no retry."""
        tries = [None] + ([RETRY_CTX] if model == "27b" else [])
        for i, ctx in enumerate(tries):
            self.expect_live = False        # a start-up exit is handled here, not by the watchdog
            argv = build_run_argv(frozen, model, self.gid or _gid(), ctx=ctx)[2:]
            with self.lock:                 # never (re)create ae-live after an abort, nor next to a running production
                self.check_abort()
                if self.prod_running() is not False:
                    self.abort_restore("production is running (or unreadable) right before docker run ae-live")
                    self.check_abort()
                rc, out = self.docker("run", *argv, timeout=120)
            if rc != 0:
                res["error"] = f"docker run failed: {out.strip()[:200]}"
                return False
            self.health_fails = 0
            self.healthy_once = False
            if self.wait_healthy():
                self.expect_live = True
                res["ctx_used"] = ctx or ctx_of(frozen["models"][model]["flags"])
                res["health_s"], res["t_ready_log"] = self.health_s, self.t_ready_log
                return True
            self.docker("rm", "-f", LIVE, timeout=60)
            res["error"] = f"server not healthy within {HEALTH_WAIT_S:.0f} s" + (f" (retried at -c {RETRY_CTX})" if i else "")
            if i + 1 < len(tries):
                self.log(f"not healthy: retrying once at -c {RETRY_CTX}")
                res.setdefault("retries", []).append({"after": res["error"], "ctx": RETRY_CTX})
        return False

    def run_model(self, model: str, frozen: dict) -> int:
        step = f"run-{model}"
        start, end = SLOTS[model]
        bad = self.window_problem(step)
        now = self.h.now()
        if not bad and not self.ignore_window and now > hhmm_today(now, end) - dt.timedelta(minutes=10):
            bad = f"{now:%H:%M}Z is too close to the end of the {model} slot ({end}Z)"
        if not bad and not self.ignore_window and now < hhmm_today(now, WINDOW_START) - dt.timedelta(minutes=10):
            bad = f"{now:%H:%M}Z is more than 10 min before the {WINDOW_START}Z window start"
        if not bad and model not in frozen["models"]:
            bad = f"{model} missing from frozen.json"
        if not bad and self.abort.is_set():
            bad = f"run already aborted ({self.abort_reason})"
        if bad:
            return self.verdict(step, False, "skipped: " + bad)
        if self.prod_running() is not False:
            return self.verdict(step, False, "production is not stopped (run stop-prod first)")
        mem = self.h.mem_available_gb()
        if mem is None or mem < MEM_FLOOR_GB:
            return self.verdict(step, False, f"MemAvailable {mem} GB < {MEM_FLOOR_GB}")
        if model == "flashnext":
            mem = self.flashnext_mem_wait()
            if mem is None:
                return self.verdict(step, False, f"skipped: MemAvailable < {FN_MEM_FLOOR_GB:.0f} GB after {FN_MEM_WAIT_S:.0f} s "
                                                 "(Flash-Next aborted; production is restored at the end)")
        if not self.armed:
            self.arm()
        self.start_watchdog()
        start_dt = hhmm_today(self.h.now(), WINDOW_START)
        if not self.ignore_window and self.h.now() < start_dt:
            self.log(f"waiting for {WINDOW_START}Z before starting ae-live (watchdog running)")
            while self.h.now() < start_dt:
                self.check_abort()
                self.h.sleep(min(10.0, (start_dt - self.h.now()).total_seconds()))
        m = frozen["models"][model]
        self.frozen_models = frozen["models"]
        res: dict = {"model": model, "image": frozen["image"], "started": self.h.now().isoformat()}
        try:
            res["cache_label"] = self.cache_label(m["gguf"])
            job = None
            import live_launch
            # council r2 item 4 (AE_PRELOAD=1): the bytes the load reads are read ahead with the container start,
            # and the CPU-expert prewarm follows them (the load waits on the first, only the first request on the second)
            preload = preload_for(live_launch.CACHECTL, m) if os.environ.get("AE_PRELOAD") == "1" else None
            if model == "flashnext":
                # council r1 item 3: the CPU-expert prewarm runs while the container loads (both read the same disk;
                # ~45 GB together instead of 36 s prewarm + 18.5 s load one after the other); joined before any request
                pre, resid = (prewarm_for(x, m) for x in live_launch.warmup_cmds())
                if preload:
                    pre = ["bash", "-c", f"{shlex.join(preload)}; {shlex.join(pre)}"]
                job = self.h.spawn(pre, 900)
                self.log("cachectl " + ("preload then prewarm" if preload else "prewarm") + " started next to the container start")
            elif preload:
                job = self.h.spawn(preload, 900)
                self.log("cachectl preload started next to the container start")
            try:
                healthy = self.launch_healthy(model, frozen, res)
            except BaseException:
                if job is not None:
                    job.kill()          # an abort never leaves the prewarm reading behind it
                raise
            if job is not None and model != "flashnext":
                rc, out = job.wait()
                self.log(f"cachectl preload rc {rc}: {out.strip()[-200:]}")
                res["warmup"] = {"preload_rc": rc, "preload_out": out[-1000:], "overlapped": True}
                job = None
            if job is not None:
                rc, out = job.wait()
                self.log(f"cachectl {'preload+' if preload else ''}prewarm rc {rc}: {out.strip()[-300:]}")
                rc2, out2 = self.h.run(resid, 120)
                self.log(f"cachectl residency rc {rc2}: {out2.strip()[-300:]}")
                res["warmup"] = {"prewarm_rc": rc, "prewarm_out": out[-1000:], "residency": out2[-1500:],
                                 "overlapped": True, "preload": bool(preload)}
                if rc == 0:
                    res["cache_label"] = "warm cache (cachectl prewarm next to the load)"
                self.check_abort()
            if not healthy:
                return self._finish_model(model, res, False)
            ctx = res["ctx_used"]
            c = self.make_client(BASE)
            r = self.checks_fn(c, model, self.log)
            self.check_abort()
            small = needle_small(c, self.filler, self.log, sleep=self.h.sleep)
            self.check_abort()
            target, label = NEEDLE_TARGETS[model], NEEDLE_CTX_LABEL[model]
            cap = CAPS_S[model]
            stop_dt = hhmm_today(self.h.now(), LONG_BLOCK_STOP[model])
            secs_left = (stop_dt - self.h.now()).total_seconds()
            if not self.ignore_window and secs_left < cap + 240:
                big = {"skipped": f"{label // 1024}K not measured in window (cannot finish before {LONG_BLOCK_STOP[model]}Z, "
                                  f"cap {cap:.0f} s + questions)"}
            elif ctx < target + 512:
                big = {"skipped": f"{label // 1024}K not measured in window (-c {ctx} too small)"}
            else:
                stop_at = None if self.ignore_window else time.time() + secs_left
                big = needle_block(c, model, cap, self.filler, self.log, sleep=self.h.sleep, aborted=self.abort.is_set,
                                   target=target, ctx_label=label, stop_at=stop_at)
            self.log(big.get("skipped") or f"{label // 1024}K block done: recall {big.get('recall')}")
            self.check_abort()
            nd = small if big.get("skipped") else big
            if big.get("skipped"):
                nd = dict(small, long_block=big["skipped"])
            res["needles"] = {"small_32k": small, "long": big}
            res["checks"] = r
            r.setdefault("checks", {})["needles"] = nd
            import live_test
            r["table"] = live_test.threshold_table(model, r, nd["ctx"])
            bad_rows = [x for x in r["table"] if x["status"] == "FAIL"]
            r["overall"] = "FAIL" if bad_rows or r.get("errors") else "PASS"
            if "started" in r:
                live_test.write_record(r, self.state_dir)
            res["accept"] = self.draft_acceptance()
            res["overall"] = r.get("overall")
            self.save(f"{model}.json", res)
            self.hold_for_chat(model)
            return self._finish_model(model, res, res["overall"] == "PASS")
        except Aborted:
            res["error"] = f"aborted: {self.abort_reason}"
            self.save(f"{model}.json", res)
            raise
        except Exception as e:  # noqa: BLE001
            res["error"] = f"{type(e).__name__}: {e}"
            return self._finish_model(model, res, False)

    def hold_for_chat(self, model: str) -> None:
        """li75 B: keep ae-live up for the owner's chat until HOLD_UNTIL[model] (watchdog stays on). `touch <state>/NEXT`
        ends the hold early; Ctrl-C ends the whole run with a restore."""
        if not self.hold:
            return
        until = hhmm_today(self.h.now(), HOLD_UNTIL[model])
        if self.h.now() >= until:
            return
        self.log(f"READY FOR CHAT: {model} on ae-live until {HOLD_UNTIL[model]}Z (end early: touch {self.next_flag})")
        while self.h.now() < until:
            self.check_abort()
            if self.h.exists(self.next_flag):
                try:
                    os.remove(self.next_flag)
                except OSError:
                    pass
                self.log("hold ended early (NEXT flag)")
                return
            self.h.sleep(min(10.0, max(1.0, (until - self.h.now()).total_seconds())))
        self.log(f"hold ended at {HOLD_UNTIL[model]}Z")

    def draft_acceptance(self) -> float | None:
        """Best effort: accepted/drafted from the server's /metrics counters (None if the names are not there)."""
        code, body = self.h.http_get(f"{BASE}/metrics", 10)
        if code != 200:
            return None
        acc = dr = None
        for ln in body.splitlines():
            m = re.match(r"^([a-z_:]+)\s+([0-9.eE+-]+)$", ln)
            if not m or "draft" not in m.group(1):
                continue
            if "accept" in m.group(1):
                acc = float(m.group(2))
            elif "drafted" in m.group(1) or m.group(1).endswith("_n_draft_total"):
                dr = float(m.group(2))
        return round(acc / dr, 3) if acc is not None and dr else None

    def _finish_model(self, model: str, res: dict, ok: bool) -> int:
        self.expect_live = False
        if not self.abort.is_set():
            rc, _ = self.docker("stop", "-t", "30", LIVE, timeout=120)
            self.docker("rm", "-f", LIVE, timeout=60)
            if model in self.frozen_models:
                import live_launch
                rc, out = self.h.run(drop_gpu_pages_argv(live_launch.CACHECTL, self.frozen_models[model]), 120)
                self.log(f"cachectl drop dense,gpu_experts rc {rc}: {out.strip()[-200:]}")
        self.save(f"{model}.json", res)
        self.results[model] = res
        nd = (res.get("needles") or {}).get("long") or {}
        sm = (res.get("needles") or {}).get("small_32k") or {}
        tbl = {x["name"]: x.get("value") for x in (res.get("checks") or {}).get("table", [])}
        detail = (f"{res.get('cache_label', '?')}; overall {res.get('overall')}; 32K needle recall {sm.get('recall')}; "
                  f"long block: {nd.get('skipped') or nd.get('mode')} recall {nd.get('recall')}; "
                  f"decode @4K {tbl.get('decode @4K')} short {tbl.get('decode short')} acceptance {res.get('accept')}"
                  + (f"; ERROR {res['error']}" if res.get("error") else ""))
        return self.verdict(f"run-{model}", ok, detail)

    # ---- restore
    def restore(self) -> int:
        """Ctrl-C / SIGTERM / SIGHUP are ignored while restoring, so a second interrupt cannot leave production stopped."""
        with no_signals():
            return self._restore()

    def _restore(self) -> int:
        self.log("restore: removing ae-live, starting production")
        self.docker("rm", "-f", LIVE, timeout=120)
        self.expect_live = False
        pre = None
        txt = self.h.read(os.path.join(self.state_dir, "prod.json"))
        if txt:
            try:
                pre = json.loads(txt)
            except ValueError:
                self.log("WARN prod.json unreadable")
        info = self.prod_info()
        if info and not info["running"]:
            self.docker("start", PROD, timeout=120)
        elif info is None:
            self.docker("start", PROD, timeout=120)
        healthy = False
        end = self.h.now() + dt.timedelta(seconds=300)
        while self.h.now() < end:
            rc, out = self.h.run(["docker", "inspect", "-f", "{{.State.Health.Status}}", PROD], 20)
            if rc == 0 and out.strip() == "healthy":
                healthy = True
                break
            self.h.sleep(5)
        st, body = self.h.http_get(ROUTER_MODELS, 15)
        try:
            n_models = len(json.loads(body)["data"])
        except (ValueError, KeyError, TypeError):
            n_models = None
        info = self.prod_info() or {}
        problems = []
        if not healthy:
            problems.append("production not healthy within 300 s")
        if not n_models:
            problems.append(f"router /models did not answer (http {st})")
        if pre:
            for k in ("devices", "memory", "memory_swap"):
                if info.get(k) != pre.get(k):
                    problems.append(f"{k} changed: before {pre.get(k)} after {info.get(k)}")
        else:
            self.log("WARN no prod.json: device mapping / memory limit not compared")
        self.restored = not problems
        self.restored_at = self.h.now()
        self.log("EVIDENCE restore: " + json.dumps({
            "production_started_at": info.get("started_at"), "healthy": healthy, "router_models": n_models,
            "devices_before": pre and pre.get("devices"), "devices_after": info.get("devices"),
            "memory_before": pre and pre.get("memory"), "memory_after": info.get("memory"),
            "swap_before": pre and pre.get("memory_swap"), "swap_after": info.get("memory_swap")}))
        self.end_report()
        return self.verdict("restore", not problems, "; ".join(problems) or "production healthy, router lists models, device mapping and memory limit unchanged")

    def end_report(self) -> None:
        """5-line end report + the ledger line (li75 B); printed to run.log and written to report.txt."""
        def tg4k(m):
            r = self.results.get(m) or {}
            t = {x["name"]: x.get("value") for x in (r.get("checks") or {}).get("table", [])}
            v = t.get("decode @4K")
            return f"{m} tg4k {v if v is not None else 'n/a'}/acc {r.get('accept') if r.get('accept') is not None else 'n/a'}"

        def long(m):
            lg = ((self.results.get(m) or {}).get("needles") or {}).get("long")
            if lg is None:
                return f"{m} not run"
            return lg.get("skipped") or f"{lg.get('mode')} recall {lg.get('recall')}"
        z = self.restored_at
        zs = f"{z:%H:%M}Z" if z and self.restored else "NOT CONFIRMED"
        fz = None
        try:
            fz = load_frozen(self.frozen_path, self.h)["image"]
        except FrozenError:
            pass
        lines = [f"1. image {fz}; models run: {', '.join(self.results) or 'none'}",
                 f"2. {tg4k('27b')}; {tg4k('flashnext')}",
                 f"3. long blocks: {long('27b')}; {long('flashnext')}",
                 f"4. records: {self.state_dir}/ (27b.json, flashnext.json, run.log)",
                 f"5. production restored {zs}",
                 f"LEDGER: {self.h.now():%Y-%m-%d} live test | image {fz} | {tg4k('27b')} | {tg4k('flashnext')} | "
                 f"128K {long('27b')} | {self.state_dir}/ | prod restored {zs}"]
        for ln in lines:
            self.log("REPORT " + ln)
        try:
            with open(os.path.join(self.state_dir, "report.txt"), "w") as f:
                f.write("\n".join(lines) + "\n")
        except OSError as e:
            self.log(f"WARN report.txt not written: {e}")

    # ---- all
    def _all_inner(self) -> int:
        if self.preflight() != 0:
            return 1
        if self.stop_prod() != 0:
            return 1
        rc = 0
        try:
            fz = load_frozen(self.frozen_path, self.h)
            self.start_watchdog()
            rc |= self._all_inner_models(fz)
        except FrozenError as e:
            self.log(f"frozen.json: {e}")
            return 1
        except Aborted as e:
            self.log(f"run aborted: {e}")
            return 2
        return rc

    def _all_inner_models(self, fz: dict, skip_27b: bool = False) -> int:
        rc = 0
        for model in ("27b", "flashnext"):
            self.check_abort()
            if model == "27b" and skip_27b:
                continue
            if model == "flashnext":
                now = self.h.now()
                if not self.ignore_window and now >= hhmm_today(now, SKIP_FLASHNEXT_AFTER):
                    rc |= self.verdict("run-flashnext", False, f"skipped: 27B block overran {SKIP_FLASHNEXT_AFTER}Z")
                    continue
            rc |= self.run_model(model, fz)
        return rc

    def all(self) -> int:
        result, rrc = 1, 0
        try:
            result = self._all_inner()
        except BaseException as e:      # Ctrl-C / SIGTERM / SIGHUP / bugs: restore in finally, then re-raise
            self.log(f"interrupted: {type(e).__name__}: {e}")
            raise
        finally:
            with no_signals():
                self.stop_watchdog()
                if self.prod_stop_attempted or self.abort.is_set():
                    rrc = self.restore()
        return result or rrc


def _gid() -> str:
    from ae.launch import render_gid
    return render_gid()


def _default_client(base: str):
    import live_test
    c = live_test.Live(base)
    c.model_name = "ae-demo"
    return c


def _default_checks(c, model: str, log):
    import live_test
    return live_test.run_checks(c, model, 131072, 3, 1, None, ["chat", "speed", "tools"], log=log,
                                vram_fn=lambda: live_test.vram_resident_gib(LIVE))


def main(argv=None, host: Host | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["preflight", "stop-prod", "run-27b", "run-flashnext", "restore", "all"])
    ap.add_argument("--frozen", default=os.path.join(ROOT, "state", "live", "frozen.json"))
    ap.add_argument("--state-dir", help="default state/live/<UTC date>")
    ap.add_argument("--ignore-window", action="store_true", help="drill only: skip the 09:55Z / slot / ban time guards")
    ap.add_argument("--no-hold", action="store_true", help="stop ae-live right after the checks (no owner-chat hold)")
    a = ap.parse_args(argv)
    host = host or Host()
    sd = a.state_dir or os.path.join(ROOT, "state", "live", host.now().strftime("%Y-%m-%d"))
    from live_test import LC_FILLER
    r = Runner(host, sd, a.frozen, a.ignore_window, make_client=_default_client, checks_fn=_default_checks,
               filler=LC_FILLER, hold=not a.no_hold)

    def on_signal(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, on_signal)
    r.log(f"live_run {a.step} (frozen {a.frozen})")
    try:
        if a.step == "preflight":
            return r.preflight()
        if a.step == "stop-prod":
            rc = r.stop_prod()
            if rc != 0 and r.prod_stop_attempted:
                r.log("stop-prod failed after the stop was attempted: restoring production")
                r.restore()
            return rc
        if a.step == "restore":
            return r.restore()
        if a.step == "all":
            return r.all()
        fz = load_frozen(a.frozen, host)
        try:
            return r.run_model(a.step.split("-", 1)[1], fz)
        except Aborted:
            return 2
        finally:
            with no_signals():
                r.stop_watchdog()
                if r.abort.is_set():
                    r.restore()
    except FrozenError as e:
        return r.verdict(a.step, False, f"frozen.json: {e}")
    except KeyboardInterrupt as e:
        with no_signals():
            r.log(f"interrupted: {e}")
            if a.step != "all" and (a.step.startswith("run-") or r.prod_stop_attempted):   # all() restored in its finally
                r.restore()
        return 2


if __name__ == "__main__":
    sys.exit(main())
