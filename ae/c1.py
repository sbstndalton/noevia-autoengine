"""Protocol C1 run records (INTEGRATION-PLAN.md section 0, rule 3): the cache state written next to every ae iter result.

A record holds, per run: MemAvailable / Cached before the launch, before the measured window and at the end;
loadavg; the major-fault count of the server (container cgroup `pgmajfault`, else /proc/<pid>/stat field 12) at the
start and end of the measured window and its delta; the previous evalq job (name and model); and the residency of the
model GGUF (whole file via `fincore`, per tensor class via mincore) before the load and after the window.
A run with major faults inside the measured window, on a config whose weights are read from host RAM, is marked
`cache_unstable` and supports no claim in either direction.
"""
from __future__ import annotations

import ctypes
import glob
import json
import mmap
import os
import re
import shutil
import subprocess
import threading
import time

EVALS = os.path.expanduser("~/noevia-work/evals")
AE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNK_PAGES = 1 << 18
_LOWBIT = bytes(i & 1 for i in range(256))          # mincore vector size per call (1 GiB of file)


# ---------- host counters ----------
def meminfo(path: str = "/proc/meminfo") -> dict:
    out = {}
    try:
        with open(path) as f:
            for line in f:
                k, _, v = line.partition(":")
                if k in ("MemAvailable", "Cached", "SwapFree", "MemFree"):
                    out[k + "_gb"] = round(int(v.split()[0]) / 2**20, 2)
    except (OSError, ValueError):
        pass
    return out


# Host noise in a measured window (lead 2026-11-14 11:51Z): CPU time on the P-cores (NOISE_CPUS, 0-15) used by
# anything OTHER than the measured server's container = busy jiffies on those CPUs minus the container cgroup's
# usage_usec over the same interval, in cores. Above NOISY_CORES averaged over the window the run is NOISY (no speed
# claim). E-core builds (16-23) do not count; Flash-Next's own -t 16 does not count. The container's own time on
# E-cores is subtracted too, so noise can only be under-, never over-counted; it is clamped at 0.
# The 1-min load average is still sampled (every LOAD_SAMPLE_S) and logged next to it, for reference only.
NOISE_CPUS = os.environ.get("AE_NOISE_CPUS", "0-15")
NOISY_CORES = float(os.environ.get("AE_NOISY_CORES", "1.5"))
LOAD_SAMPLE_S = float(os.environ.get("AE_LOAD_SAMPLE_S", "5"))


def cpu_list(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def cpu_busy_jiffies(cpus: list[int], path: str = "/proc/stat") -> tuple[int, int] | None:
    """(busy, total) jiffies summed over `cpus`; busy = total - idle - iowait."""
    want, busy, total, seen = set(cpus), 0, 0, 0
    try:
        with open(path) as f:
            for line in f:
                if not line.startswith("cpu") or line.startswith("cpu "):
                    continue
                name, *vals = line.split()
                n = int(name[3:])
                if n not in want:
                    continue
                v = [int(x) for x in vals]
                t = sum(v[:8])                              # user..steal (guest is inside user)
                busy += t - v[3] - v[4]
                total += t
                seen += 1
    except (OSError, ValueError):
        return None
    return (busy, total) if seen == len(want) else None


def container_cpu_usec(container: str, docker=None) -> int | None:
    """usage_usec of the container's cgroup (all its processes, any CPU)."""
    docker = docker or _docker
    try:
        cid = docker("inspect", "-f", "{{.Id}}", container).split()
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if not cid:
        return None
    try:
        with open(f"/sys/fs/cgroup/system.slice/docker-{cid[0]}.scope/cpu.stat") as f:
            for line in f:
                k, _, v = line.partition(" ")
                if k == "usage_usec":
                    return int(v)
    except (OSError, ValueError):
        return None
    return None


def noise_cores(b0: tuple[int, int] | None, b1: tuple[int, int] | None, u0: int | None, u1: int | None,
                dt: float, ncpus: int, hz: int | None = None) -> float | None:
    """Busy cores on the noise CPUs minus the container's cores over dt seconds; None if unmeasurable."""
    if not b0 or not b1 or dt <= 0:
        return None
    hz = hz or os.sysconf("SC_CLK_TCK")
    busy = (b1[0] - b0[0]) / hz / dt
    own = (u1 - u0) / 1e6 / dt if isinstance(u0, int) and isinstance(u1, int) else 0.0
    return round(max(0.0, min(float(ncpus), busy - own)), 2)




def loadavg(path: str = "/proc/loadavg") -> list[float] | None:
    try:
        with open(path) as f:
            return [float(x) for x in f.read().split()[:3]]
    except (OSError, ValueError):
        return None


def majflt_from_stat(text: str) -> int | None:
    """Field 12 (majflt) of /proc/<pid>/stat; the comm field may hold spaces and parentheses."""
    try:
        rest = text[text.rindex(")") + 2:].split()
        return int(rest[9])                 # fields after comm start at 3 (state); majflt is field 12
    except (ValueError, IndexError):
        return None


def majflt_from_memstat(text: str) -> int | None:
    for line in text.splitlines():
        k, _, v = line.partition(" ")
        if k == "pgmajfault":
            try:
                return int(v)
            except ValueError:
                return None
    return None


def server_majflt(container: str, docker=None) -> int | None:
    """Major faults of the server process: the container cgroup's pgmajfault (covers every process in it), else the
    container's main pid. None when neither is readable."""
    docker = docker or _docker
    try:
        cid = docker("inspect", "-f", "{{.Id}} {{.State.Pid}}", container).split()
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if not cid:
        return None
    try:
        with open(f"/sys/fs/cgroup/system.slice/docker-{cid[0]}.scope/memory.stat") as f:
            v = majflt_from_memstat(f.read())
        if v is not None:
            return v
    except OSError:
        pass
    if len(cid) > 1 and cid[1].isdigit() and cid[1] != "0":
        try:
            with open(f"/proc/{cid[1]}/stat") as f:
                return majflt_from_stat(f.read())
        except OSError:
            pass
    return None


def _docker(*args) -> str:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=30, check=True).stdout.strip()


# ---------- previous job ----------
_LOG = re.compile(r"^(\S+) \[evalq\] (START|DONE|FAIL\w*|KILL\w*|TIMEOUT\w*) (\S+)")


def previous_job(log_path: str | None = None, evals: str = EVALS) -> dict:
    """The evalq job that finished before the one now running (the last START line is ours), with its model."""
    log_path = log_path or os.path.join(evals, "logs", "evalq.log")
    try:
        with open(log_path, errors="replace") as f:
            lines = f.read().splitlines()[-4000:]
    except OSError:
        return {"job": None, "model": None}
    ev = [m.groups() for m in map(_LOG.match, lines) if m]
    starts = [i for i, e in enumerate(ev) if e[1] == "START"]
    if not starts:
        return {"job": None, "model": None}
    cur = ev[starts[-1]][2]
    prev = None
    for when, kind, job in reversed(ev[:starts[-1]]):
        if kind != "START" and job != cur:
            prev = (when, job)
            break
    if prev is None:
        return {"job": None, "model": None, "current": cur}
    return {"job": prev[1], "ended": prev[0], "model": job_model(prev[1], evals), "current": cur}


def job_model(job: str, evals: str = EVALS, ae_root: str | None = AE_ROOT) -> str | None:
    """Model of a finished job: the plan of an `iter-run STEP` / `iter-abab` job, else the first *.gguf it names."""
    paths = [p for d in ("done", "failed", "running", "cancelled") for p in glob.glob(os.path.join(evals, d, job + ".job"))]
    if not paths:
        return None
    try:
        with open(paths[0], errors="replace") as f:
            txt = f.read()
    except OSError:
        return None
    m = re.search(r"ae\.cli iter-run (\S+)", txt) or re.search(r"ae\.cli iter-abab (\S+)", txt)
    if m and ae_root:
        pp = os.path.join(ae_root, "state", "iterations", m.group(1), "plan.json")
        try:
            with open(pp) as f:
                return ",".join(os.path.basename(x["gguf"]) for x in json.load(f)["models"])
        except (OSError, ValueError, KeyError):
            pass
    m = re.search(r"([\w.+-]+\.gguf)", txt)
    return m.group(1) if m else (m2.group(1) if (m2 := re.search(r"ae\.cli iter-run (\S+)", txt)) else None)


# ---------- file residency ----------
def _fincore(paths: list[str]) -> dict | None:
    exe = shutil.which("fincore")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "-b", "-J", *paths], capture_output=True, text=True, timeout=120)
        rows = json.loads(r.stdout)["fincore"]
        size = sum(int(x["size"]) for x in rows)
        res = sum(int(x["res"]) for x in rows)
        return {"bytes": size, "resident_bytes": res, "fraction": round(res / size, 4) if size else 0.0, "via": "fincore"}
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return None


_libc = None


def _libc_fns():
    global _libc
    if _libc is None:
        _libc = ctypes.CDLL(None, use_errno=True)
        _libc.mmap.restype = ctypes.c_void_p
        _libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        _libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        _libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    return _libc


def mincore_ranges(path: str, ranges: list[tuple[int, int]] | None = None) -> tuple[int, int]:
    """(resident_bytes, total_bytes) of the given (offset, length) byte ranges of a file (whole file when None),
    counted in whole pages. Maps the file read-only and asks mincore; nothing is faulted in."""
    size = os.path.getsize(path)
    if size == 0:
        return 0, 0
    page = mmap.PAGESIZE
    libc = _libc_fns()
    fd = os.open(path, os.O_RDONLY)
    try:
        base = libc.mmap(None, size, 1, 1, fd, 0)       # PROT_READ, MAP_SHARED
        if base in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), "mmap failed", path)
        try:
            res = tot = 0
            vec = (ctypes.c_ubyte * CHUNK_PAGES)()
            for off, ln in ranges or [(0, size)]:
                lo = off // page * page
                hi = min(size, off + ln)
                pos = lo
                while pos < hi:
                    n = min(CHUNK_PAGES * page, hi - pos)
                    npg = (n + page - 1) // page
                    if libc.mincore(base + pos, n, ctypes.addressof(vec)) != 0:
                        raise OSError(ctypes.get_errno(), "mincore failed", path)
                    res += bytes(vec)[:npg].translate(_LOWBIT).count(1) * page
                    tot += npg * page
                    pos += n
            return res, tot
        finally:
            libc.munmap(base, size)
    finally:
        os.close(fd)


def class_ranges(gguf_path: str, n_cpu_moe: int | None = None) -> dict:
    """shard path -> {tensor class -> [(file offset, bytes)]} from the GGUF tensor tables (header only). Routed experts
    of the first n_cpu_moe blocks are `cpu_experts`, the rest `gpu_experts`; without n_cpu_moe all are `cpu_experts`.
    Class names follow rust/cachectl: dense, gpu_experts, cpu_experts, cpu_lookup (plus mtp)."""
    from .gguf import read_gguf
    from .model import classify
    g = read_gguf(gguf_path)
    n_blocks = int(g.get("block_count", 0))
    n_mtp = int(g.get("nextn_predict_layers", 0) or 0)
    mtp_from = n_blocks - n_mtp if n_mtp else None
    out: dict = {}
    for t in g.tensors:
        cls, layer = classify(t.name, mtp_from)
        if cls == "experts":
            cls = "cpu_experts" if (not n_cpu_moe or (layer is not None and layer < n_cpu_moe)) else "gpu_experts"
        elif cls == "embed":
            cls = "cpu_lookup"      # token_embd / per_layer_token_embd: host-side row lookups (new token ids fault rows in)
        else:
            cls = "dense" if cls != "mtp" else "mtp"
        out.setdefault(g.paths[t.shard], {}).setdefault(cls, []).append((t.data_start + t.offset, t.nbytes))
    return out


def residency(gguf_path: str, by_class: bool = True, n_cpu_moe: int | None = None) -> dict:
    """Page-cache residency of the model file(s): whole file (fincore when installed, else mincore) and, with
    by_class, the routed-expert byte ranges versus everything else. Errors are recorded, never raised."""
    from .gguf import shard_paths
    paths = shard_paths(gguf_path)
    out: dict = {}
    try:
        tot = _fincore(paths)
        if tot is None:
            parts = [mincore_ranges(p) for p in paths]
            r, t = sum(x[0] for x in parts), sum(x[1] for x in parts)
            tot = {"bytes": t, "resident_bytes": r, "fraction": round(r / t, 4) if t else 0.0, "via": "mincore"}
        out["file"] = tot
        if by_class:
            acc: dict = {}
            for p, classes in class_ranges(gguf_path, n_cpu_moe).items():
                for cls, rg in classes.items():
                    r, t = mincore_ranges(p, rg)
                    a = acc.setdefault(cls, [0, 0])
                    a[0] += r
                    a[1] += t
            out["classes"] = {c: {"bytes": t, "resident_bytes": r, "fraction": round(r / t, 4) if t else 0.0}
                              for c, (r, t) in acc.items()}
    except Exception as e:                                          # noqa: BLE001 - a record, not a gate
        out["error"] = f"{type(e).__name__}: {e}"
    return out


# ---------- the run record ----------
def cachectl_bin() -> str | None:
    """rust/cachectl's binary (b50-opus-s0) when built: $AE_CACHECTL, else the autoengine tree's release build.
    Interface (b50-opus-s0 20:50Z): `residency --gguf F [--n-cpu-moe N]` -> JSON classes/total/mem_available/cached/mlocked;
    `faults --container NAME` -> {"majflt": N}."""
    for c in (os.environ.get("AE_CACHECTL"), os.path.join(AE_ROOT, "rust", "cachectl", "target", "release", "cachectl")):
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def cachectl_raw(args: list[str]) -> dict | str | None:
    """Raw cachectl output (parsed JSON, else the text) for a record; None when the binary is absent or fails.
    Our own numbers stay the primary fields; this is the cross-check once cachectl is merged."""
    exe = cachectl_bin()
    if not exe:
        return None
    try:
        r = subprocess.run([exe, *args], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    try:
        return json.loads(r.stdout)
    except ValueError:
        return r.stdout.strip() or None


def _snap(models_gguf: str | None, container: str, with_residency: bool, n_cpu_moe: int | None = None) -> dict:
    s = {"t": round(time.time(), 1), **meminfo(), "loadavg": loadavg(), "majflt": server_majflt(container) if container else None}
    if with_residency and models_gguf:
        s["residency"] = residency(models_gguf, n_cpu_moe=n_cpu_moe)
        raw = cachectl_raw(["residency", "--gguf", models_gguf] + (["--n-cpu-moe", str(n_cpu_moe)] if n_cpu_moe else []))
        if raw is not None:
            s["cachectl_residency"] = raw
    if container:
        raw = cachectl_raw(["faults", "--container", container])
        if raw is not None:
            s["cachectl_faults"] = raw
    return s


class RunRecord:
    """start() before the launch, window_start() once the server is healthy (just before the measured window),
    finish() before the container stops. `scope` = the config reads weights from host RAM during decode (rule 1)."""

    def __init__(self, gguf_abs: str | None, container: str, scope: bool, ae_root: str | None = None,
                 n_cpu_moe: int | None = None):
        self.gguf, self.container, self.scope = gguf_abs, container, bool(scope)
        self.ncm = n_cpu_moe or None
        self.rec: dict = {"protocol": "C1", "scope_host_ram": self.scope}
        try:
            self.rec["previous_job"] = previous_job()
            if ae_root and self.rec["previous_job"].get("job") and not self.rec["previous_job"].get("model"):
                self.rec["previous_job"]["model"] = job_model(self.rec["previous_job"]["job"], ae_root=ae_root)
        except Exception as e:                                      # noqa: BLE001
            self.rec["previous_job"] = {"error": f"{type(e).__name__}: {e}"}
        self.rec["before_load"] = _snap(gguf_abs, "", True, self.ncm)         # no container yet: majflt None

    def window_start(self) -> None:
        self.rec["window_start"] = _snap(self.gguf, self.container, True, self.ncm)
        self._cpus = cpu_list(NOISE_CPUS)
        self._t0, self._b0 = time.time(), cpu_busy_jiffies(self._cpus)
        self._u0 = container_cpu_usec(self.container) if self.container else None
        # 1-min load sampled through the measured window (every run, in scope or not: host load is noise for all)
        self._loads: list[float] = []
        self._stop = threading.Event()

        def sample():
            while not self._stop.wait(LOAD_SAMPLE_S):
                la = loadavg()
                if la:
                    self._loads.append(la[0])
        self._sampler = threading.Thread(target=sample, daemon=True)
        self._sampler.start()

    def finish(self) -> dict:
        end = _snap(self.gguf, self.container, True, self.ncm)
        self.rec["window_end"] = end
        if getattr(self, "_sampler", None):
            self._stop.set()
            self._sampler.join(timeout=LOAD_SAMPLE_S + 5)
        seen = list(getattr(self, "_loads", []))
        for snap in (self.rec.get("window_start") or {}, end):
            if snap.get("loadavg"):
                seen.append(snap["loadavg"][0])
        self.rec["load_max_window"] = max(seen) if seen else None
        if getattr(self, "_t0", None) is not None:
            b1 = cpu_busy_jiffies(self._cpus)
            u1 = container_cpu_usec(self.container) if self.container else None
            self.rec["noise_cores"] = noise_cores(self._b0, b1, self._u0, u1, time.time() - self._t0, len(self._cpus))
            self.rec["noise_cpus"] = NOISE_CPUS
            self.rec["own_cpu_measured"] = isinstance(self._u0, int) and isinstance(u1, int)
        nc = self.rec.get("noise_cores")
        self.rec["noisy"] = isinstance(nc, (int, float)) and nc > NOISY_CORES
        w0 = (self.rec.get("window_start") or {}).get("majflt")
        w1 = end.get("majflt")
        self.rec["majflt_window"] = (w1 - w0) if isinstance(w0, int) and isinstance(w1, int) else None
        self.rec["majflt_total"] = w1
        self.rec["mem_available_min_gb"] = min((s.get("MemAvailable_gb") for s in (
            self.rec["before_load"], self.rec.get("window_start") or {}, end) if s.get("MemAvailable_gb") is not None),
            default=None)
        self.rec["cache_unstable"] = bool(self.scope and (self.rec["majflt_window"] or 0) > 0)
        return self.rec


def summary_line(rec: dict | None) -> str:
    """One line for a table cell / log: faults, MemAvailable, load, file residency."""
    if not rec:
        return "no C1 record"
    ws, we = rec.get("window_start") or {}, rec.get("window_end") or {}
    fr = ((we.get("residency") or {}).get("classes") or {}).get("cpu_experts") or (we.get("residency") or {}).get("file") or {}
    return (f"majflt {rec.get('majflt_window')} | MemAvail {ws.get('MemAvailable_gb')}->{we.get('MemAvailable_gb')} GB | "
            f"load {(ws.get('loadavg') or [None])[0]}->{(we.get('loadavg') or [None])[0]} | "
            f"resident {fr.get('fraction')}" + (f" | noise {rec['noise_cores']} cores" if rec.get("noise_cores") is not None else "")
            + (f" | load max {rec['load_max_window']}" if rec.get("load_max_window") is not None else "")
            + (" | CACHE-UNSTABLE" if rec.get("cache_unstable") else "") + (" | NOISY" if rec.get("noisy") else ""))


# ---------- ae-cold v1: cold-start numbers from server.log (council r1 item 3, opus-4 #5) ----------
_LOG_TS = re.compile(r"^(\d+(?:\.\d+){3,4}) [IWEDT] ")
_TASK = re.compile(r"\| task (\d+) \|")
_PROMPT = re.compile(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens")
_EVAL = re.compile(r"\|\s+eval time =\s*([\d.]+) ms /\s*(\d+) tokens")
_T_MMAP = re.compile(r"AE_LOAD_TIMING mmap setup ([\d.]+) s")
_T_LOOP = re.compile(r"AE_LOAD_TIMING upload loop ([\d.]+) s \(tensor_set ([\d.]+) s, staging waits ([\d.]+) s, "
                     r"file reads ([\d.]+) s\)(?:, \d+ tensors of a ([\d.]+) GiB model)?")
_T_BUF = re.compile(r"([^\s,]+) ([\d.]+) s ([\d.]+) GiB")     # names include "Meta()" (tensor split)


def log_secs(stamp: str) -> float:
    """llama.cpp log stamp `[H.]M.SS.mmm.uuu` (time since the process started) -> seconds."""
    p = [int(x) for x in stamp.split(".")]
    s = 0
    for x in p[:-2]:
        s = s * 60 + x
    return s + p[-2] / 1e3 + p[-1] / 1e6


def cold_from_log(text: str) -> dict:
    """t_load (`load_model: loading model` -> `load_model: initializing`), t_listening (since process start) and one row
    per request in log order: TTFT = prompt eval ms (server side), decode t/s = eval tokens / eval time."""
    out: dict = {"t_load_s": None, "t_listening_s": None, "requests": [], "load_timing": []}
    t0 = t1 = None
    reqs: dict[int, dict] = {}
    for line in text.splitlines():
        m = _LOG_TS.match(line)
        if not m:
            continue
        t = log_secs(m.group(1))
        if (tm := _T_MMAP.search(line)):        # AE_LOAD_TIMING=1 (council r2 item 4): one entry per mapping / load call
            out["load_timing"].append({"mmap_s": float(tm.group(1))})
        elif (tm := _T_LOOP.search(line)):
            e = dict(zip(("loop_s", "tensor_set_s", "staging_wait_s", "file_read_s"), map(float, tm.groups()[:4])))
            if tm.group(5):     # model size (tells the draft's line from the main model's) and seconds per buffer type
                e["model_gib"] = float(tm.group(5))
                e["per_buffer"] = {b: {"s": float(x), "gib": float(g)}
                                   for b, x, g in _T_BUF.findall(line.split("per buffer: ", 1)[-1])}
            out["load_timing"].append(e)
        if "load_model: loading model" in line and t0 is None:
            t0 = t
        elif "load_model: initializing" in line and t1 is None:
            t1 = t
        elif "listening on" in line and out["t_listening_s"] is None:
            out["t_listening_s"] = round(t, 2)
        tm = _TASK.search(line)
        if not tm:
            continue
        r = reqs.setdefault(int(tm.group(1)), {"task": int(tm.group(1))})
        if (pm := _PROMPT.search(line)):
            r["ttft_ms"], r["prompt_tokens"] = float(pm.group(1)), int(pm.group(2))
        elif (em := _EVAL.search(line)):
            ms, n = float(em.group(1)), int(em.group(2))
            r["eval_tokens"] = n
            r["tg"] = round(n / (ms / 1e3), 2) if ms > 0 else None
    if t0 is not None and t1 is not None:
        out["t_load_s"] = round(t1 - t0, 1)
    out["requests"] = [r for r in reqs.values() if "ttft_ms" in r]      # dict keeps first-seen (log) order
    return out


def load_order(parsed: dict) -> list[str]:
    """Buffer types in the order the loader uploaded them (one AE_LOAD_TIMING upload line per load_all_data call, i.e.
    per buffer context; the draft's lines come after the main model's). cachectl preload reads in file order and relies on
    this being (lazy, buffer-type name) order, see tests/test_loader_order.py."""
    out = []
    for e in parsed.get("load_timing") or []:
        out += [b for b in (e.get("per_buffer") or {}) if b not in out]
    return out


def cold_summary(parsed: dict, t_healthy_s: float | None = None, t_prewarm_s: float | None = None) -> dict:
    """ae-cold v1 record: request 1 vs the median of requests 3-5 (2 is skipped: it can still carry first-use cost)."""
    import statistics
    rq = parsed.get("requests") or []
    first = rq[0] if rq else {}
    steady = rq[2:5]
    med = lambda k: statistics.median([r[k] for r in steady if r.get(k) is not None]) if any(r.get(k) is not None for r in steady) else None  # noqa: E731
    s_ttft, s_tg = med("ttft_ms"), med("tg")
    return {
        "yardstick": "ae-cold-v1", "t_prewarm_s": t_prewarm_s, "t_load_s": parsed.get("t_load_s"),
        "t_listening_s": parsed.get("t_listening_s"), "t_healthy_s": t_healthy_s,
        "req1_ttft_ms": first.get("ttft_ms"), "req1_prompt_tokens": first.get("prompt_tokens"), "req1_tg": first.get("tg"),
        "steady_ttft_ms": s_ttft, "steady_tg": s_tg, "steady_n": len(steady), "load_timing": parsed.get("load_timing") or [],
        "req1_ttft_ratio": round(first["ttft_ms"] / s_ttft, 2) if first.get("ttft_ms") and s_ttft else None,
        "requests": rq,
    }


def prewarm_secs(text: str | None) -> float | None:
    """`secs` of the last `cachectl prewarm` JSON line in a pre-run shell output."""
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        if line.startswith("{") and "prewarmed_bytes" in line:
            try:
                return float(json.loads(line)["secs"])
            except (ValueError, KeyError):
                return None
    return None


def preload_secs(text: str | None) -> float | None:
    """`secs` of the last `cachectl preload` JSON line in a pre-run shell output (council r2 item 4)."""
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        if line.startswith("{") and "preloaded_bytes" in line:
            try:
                return float(json.loads(line)["secs"])
            except (ValueError, KeyError):
                return None
    return None
