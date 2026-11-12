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

from . import bench, quality
from .launch import perplexity_argv, server_argv
from .model import load_profile
from .planner import config_id, placement, predict, _balanced_split
from .probe import meminfo, probe
from .rules import Rules
from .store import SealError, Store, model_key

SERVER = "ae-run"
PPL = "ae-ppl"
PORT = 18295
MODELS_ROOT = "/srv/noevia-models"


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def docker(*args, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)


def remove_container(name: str) -> None:
    """Remove OUR container by exact name and verify it is gone."""
    for _ in range(6):
        try:
            if not docker("ps", "-a", "-q", "--filter", f"name=^{name}$").stdout.strip():
                return
            docker("rm", "-f", name, timeout=90)
        except subprocess.TimeoutExpired:
            pass
        time.sleep(2)
    raise RuntimeError(f"container {name} could not be removed")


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


def run_server_candidate(cfg: dict, images: dict, cdir: str, tiered: bool, want_text: bool = False) -> dict:
    remove_container(SERVER)
    argv = server_argv(cfg, images, SERVER, PORT, alias="ae-candidate")
    with open(os.path.join(cdir, "launch.txt"), "w") as f:
        f.write(" ".join(argv) + "\n")
    slog = os.path.join(cdir, "server.log")
    res: dict = {"argv": argv}
    with open(slog, "w") as lf:
        p = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT)
    try:
        c = bench.Client(f"http://127.0.0.1:{PORT}")
        t0 = time.time()
        res["load_s"] = round(c.wait_healthy(1200 if tiered else 600, alive=lambda: p.poll() is None), 1)
        log(f"healthy after {res['load_s']} s")
        res.update(bench.measure(f"http://127.0.0.1:{PORT}", log=log, tiered=tiered))
        res["wall_s"] = round(time.time() - t0, 1)
        # G1 text: the reference's own greedy text (natural, synthetic, deterministic)
        texts = []
        for i in range(4 if want_text else 0):
            r = c.completion(f"Write a long, detailed essay about {bench._TOPICS[3 + i]}.\n", 512)
            texts.append(r.get("content", ""))
        if texts:
            res["g1_text"] = "\n\n".join(texts)
    except Exception as e:                                    # noqa: BLE001 - recorded, candidate fails
        res["error"] = f"{type(e).__name__}: {e}"
        log("candidate error: " + res["error"])
    finally:
        try:
            docker("stop", "-t", "20", SERVER, timeout=60)
        except subprocess.TimeoutExpired:
            pass
        remove_container(SERVER)
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
    with open(slog, errors="replace") as f:
        res["log"] = parse_server_log(f.read())
    if res["log"]["errors"] and "error" not in res:
        res["error"] = "server log: " + res["log"]["errors"][0]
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
        ok, why = _mem_ok(cfg, rules, fit.cpu_expert_bytes / 1e9)
        if not ok:
            log(f"{cid} skipped: {why}")
            results[cid] = {"error": "memory guard: " + why, "skipped": True}
            continue
        try:
            n = store.reserve_pass(mkey, cid)
        except SealError as e:
            log(str(e))
            results[cid] = {"error": str(e), "skipped": True}
            continue
        log(f"pass {n}/3 {cid} {role} {cand.get('label')} fit={fit.ok} gpus={[round(g['total'] / 2**30, 2) for g in fit.per_gpu]}")
        cdir = store.cdir(mkey, cid)
        res = run_server_candidate(cfg, images, cdir, tiered=bool(cfg.get("n_cpu_moe")),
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
