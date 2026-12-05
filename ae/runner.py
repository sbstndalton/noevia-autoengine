"""Run a plan inside an evalq job (evalq holds b50.lock, enforces timeout/idle/backup window and
removes the listed containers). Containers used: ae-run (server), ae-ppl (perplexity) - exact names.

For each candidate (reference first): reserve a pass (cap 3, keyed by candidate id), launch the
exact config, wait for health (deadline), measure (bench.measure), stop + verify removal, then the
G1 quality run. Afterwards: gate -> seal -> pick best -> update rules -> emit router entry.
"""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import time

from . import bench, c1, quality
from .launch import perplexity_argv, server_argv
from .model import load_profile
from .planner import config_id, placement, predict, _balanced_split
from .probe import meminfo, probe
from .rules import Rules
from .store import SealError, Store, model_key

SERVER = "ae-run"
PPL = "ae-ppl"
STRATA = "ae-strata"
PORT = int(os.environ.get("AE_PORT", 18295))   # tests use their own port (010c: a test server on 18295 was measured)
MODELS_ROOT = "/srv/noevia-models"
AE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def docker(*args, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)


def remove_container(name: str, deadline_s: float = 600.0) -> None:
    """Remove OUR container by exact name and verify it is gone. 013b: a tensor-split server took > 2 min to release
    the GPUs after rm -f, so wait up to deadline_s (the container is already being torn down; never touch others)."""
    t0 = time.time()
    while True:
        try:
            if not docker("ps", "-a", "-q", "--filter", f"name=^{name}$").stdout.strip():
                return
            docker("rm", "-f", name, timeout=90)
        except subprocess.TimeoutExpired:
            pass
        if time.time() - t0 > deadline_s:
            raise RuntimeError(f"container {name} could not be removed")
        time.sleep(5)


def image_ids(images: dict) -> dict:
    out = {}
    for k, v in images.items():
        try:
            r = docker("image", "inspect", "--format", "{{.Id}}", v["ref"], timeout=30)
            if r.returncode == 0:
                out[k] = r.stdout.strip()
        except subprocess.TimeoutExpired:
            pass
    return out


_BUF = re.compile(r"(SYCL\d|CPU_Mapped|SYCL_Host)\s+(model|KV|compute) buffer size =\s+([\d.]+) MiB")


def parse_server_log(text: str) -> dict:
    bufs: dict = {}
    for dev, kind, mib in _BUF.findall(text):
        key = f"{dev}.{kind}"
        bufs[key] = round(bufs.get(key, 0.0) + float(mib), 1)
    bad = [l.strip() for l in text.splitlines()
           if re.search(r"out of memory|failed to load model|failed to allocate|DEVICE_LOST|Abort was called", l)]
    return {"buffers_mib": bufs, "errors": bad[:5]}


def _mem_ok(cfg: dict, rules: Rules, cpu_expert_gb: float) -> tuple[bool, str]:
    """mmapped CPU experts are page cache (counted as available), so the guard is: production reserve
    + the RAM tier must fit in MemAvailable (else the tier thrashes from NVMe); non-tiered need ~4 GB."""
    avail = meminfo().get("MemAvailable", 0) / 1e9
    need = rules.fact("ram_reserve_gb", 18) + max(4.0, cpu_expert_gb)
    return avail >= need, f"MemAvailable {avail:.1f} GB, need {need:.1f} GB"


def container_mem_peak_gb(name: str) -> float | None:
    """Peak RAM of OUR container (cgroup v2, systemd driver): page cache of mmapped weights included."""
    try:
        cid = docker("inspect", "-f", "{{.Id}}", name, timeout=30).stdout.strip()
        with open(f"/sys/fs/cgroup/system.slice/docker-{cid}.scope/memory.peak") as f:
            return round(int(f.read()) / 1e9, 2)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def container_swap_mb(name: str) -> dict | None:
    """Swap traffic of OUR container only (cgroup v2 memory.stat pswpin/pswpout pages, memory.swap.peak bytes).
    017b lesson: /proc/vmstat pswpin is host-wide, so other agents' builds swapping made a clean run look swapped."""
    try:
        cid = docker("inspect", "-f", "{{.Id}}", name, timeout=30).stdout.strip()
        d = f"/sys/fs/cgroup/system.slice/docker-{cid}.scope"
        st = {}
        with open(d + "/memory.stat") as f:
            for line in f:
                k, _, v = line.partition(" ")
                if k in ("pswpin", "pswpout"):
                    st[k] = int(v)
        peak = 0
        if os.path.exists(d + "/memory.swap.peak"):
            with open(d + "/memory.swap.peak") as f:
                peak = int(f.read())
        return {"in_mb": round(st.get("pswpin", 0) * 4096 / 2**20, 1),
                "out_mb": round(st.get("pswpout", 0) * 4096 / 2**20, 1), "peak_mb": round(peak / 2**20, 1)}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def vram_fdinfo_gib(name: str) -> dict | None:
    """Resident VRAM per card of OUR container's main process, from the xe driver's DRM fdinfo
    (drm-pdev + drm-resident-vram0 per open DRM file); the combo image's log prints no buffer sizes."""
    try:
        out = docker("exec", name, "sh", "-c",
                     "for f in /proc/1/fdinfo/*; do grep -E 'drm-pdev|drm-resident-vram0' $f; done", timeout=30).stdout
    except subprocess.TimeoutExpired:
        return None
    per, dev = {}, None
    for line in out.splitlines():
        k, _, v = line.partition(":")
        if k == "drm-pdev":
            dev = v.strip()
        elif k == "drm-resident-vram0" and dev:
            kib = int(v.split()[0])
            per[dev] = max(per.get(dev, 0), kib)
    return {d: round(x / 1048576, 2) for d, x in sorted(per.items())} or None


def vram_gib(log: dict) -> list[float]:
    out = {}
    for k, v in (log.get("buffers_mib") or {}).items():
        dev = k.split(".")[0]
        if dev.startswith("SYCL") and dev != "SYCL_Host":
            out[dev] = out.get(dev, 0) + v
    return [round(out[d] / 1024, 2) for d in sorted(out)]


class MemWatchdog:
    """Host-wide memory guard for OUR containers (incident 2026-11-12T21:35Z: pinned/driver host allocations escaped the
    container's memory cgroup and the kernel OOM-killed the user manager). Polls MemAvailable every second; below
    the production reserve it removes the container by exact name, so the OOM killer never has to act."""
    def __init__(self, names: list[str], floor_gb: float):
        import threading
        self.names, self.floor, self.tripped, self.min_gb = names, floor_gb, None, 1e9
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(1.0):
            gb = meminfo().get("MemAvailable", 0) / 1e9
            self.min_gb = min(self.min_gb, gb)
            if gb < self.floor and not self.tripped:
                self.tripped = f"memory watchdog: MemAvailable {gb:.1f} GB < {self.floor:.0f} GB, container removed"
                log(self.tripped)
                for n in self.names:
                    try:
                        docker("rm", "-f", n, timeout=60)
                    except subprocess.TimeoutExpired:
                        pass

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(timeout=5)


def _install_signal_cleanup():
    """evalq's own watchdog kills our process group; the docker client dies but the container would keep running.
    On SIGTERM/SIGINT remove every container this runner owns, then exit."""
    import signal
    def handler(signum, frame):
        for n in (SERVER, PPL, STRATA):
            try:
                docker("rm", "-f", n, timeout=60)
            except subprocess.TimeoutExpired:
                pass
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)


def swap_in_pages() -> int:
    try:
        with open("/proc/vmstat") as f:
            for line in f:
                if line.startswith("pswpin "):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def preflight(rules: Rules, planned_host_gb: float = 0.0) -> tuple[bool, str]:
    avail = meminfo().get("MemAvailable", 0) / 1e9
    need = rules.fact("ram_reserve_gb", 18) + 8 + planned_host_gb
    return avail >= need, f"MemAvailable {avail:.1f} GB, need {need:.1f} GB (reserve + 8 GB + planned {planned_host_gb:.1f})"



def _assert_port_free(port: int, wait_s: float = 30.0) -> None:
    """010c lesson: a foreign listener on PORT answered /health after our docker run failed to bind, and its
    numbers were recorded as ours. Refuse to launch onto an occupied port (short grace for a just-removed one)."""
    import socket
    t0 = time.time()
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1)
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return
        if time.time() - t0 > wait_s:
            raise RuntimeError(f"port {port} is already in use by another listener before becoming healthy")
        time.sleep(2)


def _assert_own_server(c, cfg: dict) -> None:
    """The healthy server must be our container serving our model."""
    out = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", SERVER], capture_output=True,
                         text=True, timeout=30)
    if out.returncode != 0 or out.stdout.strip() != "true":
        raise RuntimeError(f"container {SERVER} is not running although port {PORT} answered: foreign server")
    try:
        props = c._req("/props", timeout=10)
    except Exception:  # noqa: BLE001  (engines without /props: the container check above stands)
        return
    mp = str(props.get("model_path") or "")
    if mp and os.path.basename(mp) != os.path.basename(cfg["gguf"]):
        raise RuntimeError(f"server on port {PORT} serves {mp}, not {cfg['gguf']}: foreign server")

def _write_c1(cdir: str, rec: dict) -> None:
    """The C1 run record next to the result (<cdir>/c1.json); a write failure never fails the run."""
    try:
        with open(os.path.join(cdir, "c1.json"), "w") as f:
            json.dump(rec, f, indent=1, default=str)
    except OSError as e:
        log(f"c1.json not written: {e}")


def run_server_candidate(cfg: dict, images: dict, cdir: str, tiered: bool, want_text: bool = False,
                         predicted_tg: float | None = None, post=None) -> dict:
    """post(client, res): optional extra probes on the healthy server after the yardstick, inside the C1 window
    (tools/detjob.py); its exception fails the candidate like a yardstick error."""
    remove_container(SERVER)
    try:
        _assert_port_free(PORT)
    except RuntimeError as e:
        return {"error": f"RuntimeError: {e}"}    # nothing launched: run_step refunds the pass
    argv = server_argv(cfg, images, SERVER, PORT, alias="ae-candidate")
    with open(os.path.join(cdir, "launch.txt"), "w") as f:
        f.write(" ".join(argv) + "\n")
    slog = os.path.join(cdir, "server.log")
    res: dict = {"argv": argv}
    _install_signal_cleanup()
    with open(slog, "w") as lf:
        p = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT)
    wd = MemWatchdog([SERVER], floor_gb=float(os.environ.get("AE_MEM_FLOOR_GB", 18))).__enter__()
    swap0 = swap_in_pages()
    # protocol C1 run record (cache state next to the result); host-RAM-read weights are in scope
    c1rec = c1.RunRecord(os.path.join(MODELS_ROOT, cfg["gguf"]), SERVER, bool(tiered or cfg.get("n_cpu_moe")), AE_ROOT,
                         cfg.get("n_cpu_moe"))
    try:
        c = bench.Client(f"http://127.0.0.1:{PORT}")
        t0 = time.time()
        res["load_s"] = round(c.wait_healthy(1200 if tiered else 600, alive=lambda: p.poll() is None, log_path=slog), 2)
        res["t_ready_log"] = c.t_ready_log
        log(f"healthy after {res['load_s']} s")
        _assert_own_server(c, cfg)
        slow = (predicted_tg is not None and predicted_tg < 5.0)
        if os.environ.get("AE_COLD_PROBE") == "1":       # ae-cold v1: first requests before any warm-up (default off)
            res["cold_probe"] = bench.measure_cold(f"http://127.0.0.1:{PORT}", log=log)
        c1rec.window_start()
        res.update(bench.measure_openai(f"http://127.0.0.1:{PORT}", log=log, tiered=tiered, slow=slow))
        res["wall_s"] = round(time.time() - t0, 1)
        # G1 text: the reference's own greedy text (natural, synthetic, deterministic)
        texts = []
        for i in range(4 if want_text else 0):
            r = c.completion(f"Write a long, detailed essay about {bench._TOPICS[3 + i]}.\n", 512)
            texts.append(r.get("content", ""))
        if texts:
            res["g1_text"] = "\n\n".join(texts)
        if post is not None:
            post(c, res)
    except Exception as e:                                    # noqa: BLE001 - recorded, candidate fails
        res["error"] = f"{type(e).__name__}: {e}"
        log("candidate error: " + res["error"])
    finally:
        res["c1"] = c1rec.finish()
        _write_c1(cdir, res["c1"])
        res["ram_peak_gb"] = container_mem_peak_gb(SERVER)
        res["vram_fdinfo_gib"] = vram_fdinfo_gib(SERVER)
        wd.__exit__()
        res["host_mem_min_gb"] = round(wd.min_gb, 1)
        # owner 22:20Z: a run that swaps is a failed run. Judge OUR container's swap; the host-wide count is context only.
        res["host_swap_in_mb"] = round((swap_in_pages() - swap0) * 4096 / 2**20, 1)
        cs = container_swap_mb(SERVER)
        res["container_swap"] = cs
        res["swap_in_mb"] = max(cs["in_mb"], cs["peak_mb"]) if cs else res["host_swap_in_mb"]
        if wd.tripped:
            res["error"] = wd.tripped
        try:
            docker("stop", "-t", "20", SERVER, timeout=60)
        except subprocess.TimeoutExpired:
            pass
        try:
            remove_container(SERVER)
        except RuntimeError as e:      # the measurement stands; the next launch waits for the name again
            res["cleanup_error"] = str(e)
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
    with open(slog, errors="replace") as f:
        text = f.read()
    res["log"] = parse_server_log(text)
    if "cold_probe" in res:
        res["cold"] = c1.cold_summary(c1.cold_from_log(text), t_healthy_s=res.get("load_s"))
    if res["log"]["errors"] and "error" not in res:
        res["error"] = "server log: " + res["log"]["errors"][0]
    res["vram_gib"] = list((res.get("vram_fdinfo_gib") or {}).values()) or vram_gib(res["log"])
    with open(slog, errors="replace") as f:
        m = re.search(r"failed to allocate SYCL(\d) buffer of size (\d+)", f.read())
    if m:                                       # the real compute buffer of a layout that did not fit: learn it
        res["compute_alloc_failed_mib"] = round(int(m.group(2)) / 2**20, 1)
    return res


def run_strata_candidate(cfg: dict, cdir: str, mkey: str, root: str, exe: str | None = None) -> dict:
    """Strata path: serve/server.py (host, existing venv) -> engine/launch/strata-engine.sh -> container ae-strata."""
    from . import strata_path
    remove_container(STRATA)
    tk = strata_path.tokenizer_pack(cfg["gguf"], os.path.join(root, "state", "packs", mkey))
    conf = strata_path.server_config(cfg, tk, os.path.join(cdir, "engine.log"), STRATA, "ae-candidate", exe=exe)
    cpath = strata_path.write_config(os.path.join(cdir, "strata-config.json"), conf)
    argv = strata_path.server_argv(cpath, PORT)
    with open(os.path.join(cdir, "launch.txt"), "w") as f:
        f.write(" ".join(argv) + "\n" + conf["env"]["AE_STRATA_ARGS"] + "\n")
    res: dict = {"argv": argv, "engine_flags": conf["env"]["AE_STRATA_ARGS"]}
    slog = os.path.join(cdir, "server.log")
    with open(slog, "w") as lf:
        p = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT)
    try:
        c = bench.Client(f"http://127.0.0.1:{PORT}")
        t0 = time.time()
        res["load_s"] = round(c.wait_healthy(900, alive=lambda: p.poll() is None), 1)
        log(f"strata healthy after {res['load_s']} s")
        res.update(bench.measure_openai(f"http://127.0.0.1:{PORT}", log=log))
        # MTP exactness: the logprobs run takes the one-token path; the same prompts without logprobs take the
        # speculative path. Greedy verification must give the same text.
        if cfg.get("spec"):
            oc = bench.OpenAIClient(f"http://127.0.0.1:{PORT}")
            same = 0
            prompts = bench.g2_prompts(24)[:8]
            for pr, st in zip(prompts, res["g2_steps"][:8]):
                r = oc.chat_stream(pr, 32)
                same += r["text"] == "".join(x["tok"] or "" for x in st)
            res["mtp_text_identical"] = f"{same}/{len(prompts)}"
            log(f"MTP vs one-token text identical: {res['mtp_text_identical']}")
        res["wall_s"] = round(time.time() - t0, 1)
    except Exception as e:                                    # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        log("candidate error: " + res["error"])
    finally:
        p.terminate()
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
        remove_container(STRATA)
    for fn in ("server.log", "engine.log"):
        fp = os.path.join(cdir, fn)
        if os.path.exists(fp):
            with open(fp, errors="replace") as f:
                txt = f.read()
            bad = [l.strip() for l in txt.splitlines() if re.search(r"DEVICE_LOST|out of memory|ERR |Traceback|refused", l)]
            if bad and "error" not in res:
                res["error"] = f"{fn}: {bad[0][:200]}"
    return res


def run_perplexity(cfg: dict, images: dict, workdir: str, mode: str, chunks: int, logpath: str) -> str:
    remove_container(PPL)
    argv = perplexity_argv(cfg, images, PPL, workdir, "g1-text.txt", "base.kld", mode, chunks)
    with open(logpath, "w") as lf:
        lf.write(" ".join(argv) + "\n")
        lf.flush()
        try:
            subprocess.run(argv, stdout=lf, stderr=subprocess.STDOUT, timeout=1500)
        except subprocess.TimeoutExpired:
            lf.write("TIMEOUT\n")
        finally:
            remove_container(PPL)
    with open(logpath, errors="replace") as f:
        return f.read()


def g1_base_config(ref: dict, m, hw, rules: Rules) -> dict | None:
    """The reference translated to an image that ships `perplexity` (tensor split -> layer split)."""
    if rules.images.get(ref["image"], {}).get("has_perplexity"):
        return copy.deepcopy(ref)
    img = next((k for k, v in rules.images.items() if v.get("has_perplexity") and not v.get("disabled")), None)
    if not img:
        return None
    c = copy.deepcopy(ref)
    c["image"] = img
    c["spec"] = None
    if c["split_mode"] == "tensor":
        c["env"] = {k: v for k, v in (c.get("env") or {}).items() if k != "GGML_SYCL_DEV2DEV_MEMCPY"}
        c = _balanced_split(m, hw, c, rules, "layer") or c
    return c


def run_plan(plan_path: str, root: str) -> dict:
    with open(plan_path) as f:
        doc = json.load(f)
    rules = Rules.load(os.path.join(root, "rules.json"))
    store = Store(os.path.join(root, "state"))
    hw = probe(os.path.join(root, "state"))
    gguf = doc["gguf"]
    m = load_profile(os.path.join(MODELS_ROOT, gguf))
    mkey = model_key(gguf)
    images = rules.images
    imgids = image_ids(images)
    work = os.path.join(root, "state", "tmp", mkey)
    os.makedirs(work, exist_ok=True)
    log(f"plan {mkey}: {len(doc['candidates'])} candidates; hw {hw.fingerprint()}; model {m.fingerprint}")
    results = {}
    ref_cid = None
    for cand in doc["candidates"]:
        cfg = {k: v for k, v in cand.items() if k not in ("label", "role", "predicted", "why")}
        cid = config_id(cfg)
        role = cand.get("role", "")
        if role == "reference":
            ref_cid = cid
        meta = {"role": role, "label": cand.get("label"), "predicted": predict(m, hw, cfg, rules),
                "model_fp": m.fingerprint, "hw_fp": hw.fingerprint(), "image_id": imgids.get(cfg["image"]),
                "gguf": gguf, "model": doc.get("name", m.name)}
        store.create(mkey, cfg, meta)
        if store.result(mkey, cid) and store.verify(mkey, cid):
            log(f"{cid} already sealed; reusing")
            results[cid] = store.result(mkey, cid)
            continue
        if store.result(mkey, cid) and not store.result(mkey, cid).get("error"):
            log(f"{cid} measured before a re-queue; reusing its result")
            results[cid] = store.result(mkey, cid)
            continue
        pl, fit = placement(m, hw, cfg, rules)
        host_gb = fit.cpu_expert_bytes / 1e9
        if cfg.get("tiered_by") and cfg.get("mem_limit_gb"):
            host_gb = min(host_gb, float(cfg["mem_limit_gb"]))     # the SSD sink streams the rest; the cgroup caps it
        ok, why = _mem_ok(cfg, rules, host_gb)
        if not ok:
            log(f"{cid} skipped: {why}")
            results[cid] = {"error": "memory guard: " + why, "skipped": True}
            continue
        if cfg["engine"].startswith("strata") and not os.environ.get("AE_STRATA_EXE"):
            b = os.path.join(root, "engine", "strata", cfg.get("binary", "build-sycl-aot/strata-q36"))
            if not os.path.exists(b):
                log(f"{cid} skipped (no pass spent): engine binary {b} not built")
                results[cid] = {"error": "engine binary missing", "skipped": True}
                continue
        try:
            n = store.reserve_pass(mkey, cid)
        except SealError as e:
            log(str(e))
            results[cid] = {"error": str(e), "skipped": True}
            continue
        log(f"pass {n}/3 {cid} {role} {cand.get('label')} fit={fit.ok} gpus={[round(g['total'] / 2**30, 2) for g in fit.per_gpu]}")
        cdir = store.cdir(mkey, cid)
        if cfg["engine"].startswith("strata"):
            res = run_strata_candidate(cfg, cdir, mkey, root, exe=os.environ.get("AE_STRATA_EXE"))
            res["hw_fp"] = hw.fingerprint()
            res["mem_available_after_gb"] = round(meminfo().get("MemAvailable", 0) / 1e9, 1)
            store.write_result(mkey, cid, res)
            results[cid] = res
            log(f"{cid}: tg {res.get('tg')} pp {res.get('pp')} smoke {res.get('smoke', {}).get('score')} err {res.get('error')}")
            continue
        from . import ssd_index
        res = run_server_candidate(ssd_index.resolve(cfg, gguf, root), images, cdir,
                                   tiered=bool(cfg.get("n_cpu_moe") or cfg.get("tiered_by")),
                                   want_text=(role == "reference"))
        g1_text = res.pop("g1_text", None)
        # G1
        if not res.get("error"):
            textp = os.path.join(work, "g1-text.txt")
            others_ppl = any(images.get(c["image"], {}).get("has_perplexity") for c in doc["candidates"]
                             if c.get("role") != "reference")
            if role == "reference" and g1_text and others_ppl:
                with open(textp, "w") as f:
                    f.write(g1_text)
                base = g1_base_config(cfg, m, hw, rules)
                if base:
                    out = run_perplexity(base, images, work, "base", 4, os.path.join(cdir, "g1-base.log"))
                    res["g1_base"] = {"config": base, "stats": quality.parse_kld(out),
                                      "ok": os.path.exists(os.path.join(work, "base.kld"))}
            elif images.get(cfg["image"], {}).get("has_perplexity") and os.path.exists(os.path.join(work, "base.kld")):
                out = run_perplexity(cfg, images, work, "kld", 4, os.path.join(cdir, "g1.log"))
                res["g1"] = quality.parse_kld(out)
                log(f"G1 {res['g1']}")
        res["hw_fp"] = hw.fingerprint()
        res["image_id"] = imgids.get(cfg["image"])
        res["mem_available_after_gb"] = round(meminfo().get("MemAvailable", 0) / 1e9, 1)
        store.write_result(mkey, cid, res)
        results[cid] = res
        log(f"{cid}: tg {res.get('tg')} pp {res.get('pp')} smoke {res.get('smoke', {}).get('score')} err {res.get('error')}")
    # cleanup large temp files (base logits) - ours only
    for fn in ("base.kld",):
        p = os.path.join(work, fn)
        if os.path.exists(p):
            os.remove(p)
    from .loop import ingest_model
    summary = ingest_model(root, gguf, ref_cid=ref_cid)
    log("summary: " + json.dumps(summary, default=str)[:2000])
    return summary
