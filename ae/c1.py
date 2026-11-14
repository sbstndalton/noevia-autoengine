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


# a measured window whose 1-min load average went above this is NOISY: it supports no speed claim (lead 2026-11-14
# 10:37Z; image builds on the P-cores spoiled 0526/0528). AE_NOISY_LOAD overrides; AE_LOAD_SAMPLE_S the sampling period.
NOISY_LOAD = float(os.environ.get("AE_NOISY_LOAD", "6"))
LOAD_SAMPLE_S = float(os.environ.get("AE_LOAD_SAMPLE_S", "5"))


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


# ggml types that ggml-cpu repacks on an AVX2 host when ne[1] % 8 == 0: Q4_0, Q4_K, IQ4_NL, MXFP4 (rust/cachectl
# repacked_on_avx2, mirroring ggml-cpu/repack.cpp)
REPACK_AVX2_TYPES = (2, 12, 20, 39)


def host_repacks() -> bool:
    """AVX2 host: llama's CPU experts of the repack types are copied into CPU_REPACK (anonymous) memory at load."""
    try:
        with open("/proc/cpuinfo") as f:
            return " avx2" in f.read(1 << 16)
    except OSError:
        return False


def class_ranges(gguf_path: str, n_cpu_moe: int | None = None, repack: bool | None = None) -> dict:
    """shard path -> {tensor class -> [(file offset, bytes)]} from the GGUF tensor tables (header only). Routed experts
    of the first n_cpu_moe blocks are `cpu_experts`, the rest `gpu_experts`; without n_cpu_moe all are `cpu_experts`.
    With repack (default: an AVX2 host), CPU experts that ggml-cpu repacks at load are `cpu_repacked`.
    Class names follow rust/cachectl: dense, gpu_experts, cpu_experts, cpu_lookup, cpu_repacked (plus mtp)."""
    from .gguf import read_gguf
    from .model import classify
    g = read_gguf(gguf_path)
    n_blocks = int(g.get("block_count", 0))
    n_mtp = int(g.get("nextn_predict_layers", 0) or 0)
    mtp_from = n_blocks - n_mtp if n_mtp else None
    if repack is None:
        repack = host_repacks()
    out: dict = {}
    for t in g.tensors:
        cls, layer = classify(t.name, mtp_from)
        if cls == "experts":
            cls = "cpu_experts" if (not n_cpu_moe or (layer is not None and layer < n_cpu_moe)) else "gpu_experts"
            if (cls == "cpu_experts" and repack and t.ggml_type in REPACK_AVX2_TYPES and len(t.shape) > 1
                    and t.shape[1] % 8 == 0):
                cls = "cpu_repacked"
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
        self.rec["noisy"] = bool(seen) and max(seen) > NOISY_LOAD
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
            f"resident {fr.get('fraction')}" + (f" | load max {rec['load_max_window']}" if rec.get("load_max_window") is not None else "")
            + (" | CACHE-UNSTABLE" if rec.get("cache_unstable") else "") + (" | NOISY" if rec.get("noisy") else ""))
