#!/usr/bin/env python3
"""Measure three cheap llama-server prompt-cache options on the 27B measured-best config (stdlib only).

  1. --cache-ram 8192      TTFT cold / repeat / P+50-token suffix after an unrelated prompt (host prompt cache)
  2. --slot-save-path      32K prefix: cold prefill, save slot 0, restart server, restore, continue (TTFT)
  3. --cache-reuse 256     does a prompt differing in the middle get KV-shift reuse? (server log + cache_n)
  4. --cache-disk-dir      council r3 item 6 (r3-spill): return to a 31K conversation after a 3K one. Three servers:
                           --cache-ram 2048 (live; the 31K state is over the limit), --cache-ram 8192 (text
                           reference), --cache-ram 2048 + the disk tier. TTFT of [A, reply, +50 tokens], its greedy text,
                           page residency of the spill files, and (Flash-Next) cachectl residency of cpu_experts.

    python3 tools/cache-check.py [--phases 1,2,3] [--out state/cache-check/result.json]
        [--image REF] [--env K=V ...] [--extra "server flags"] [--max-tokens N] [--model 27b|flashnext]
        [--spill-dir HOST_DIR]

--image/--env/--extra run the same phases on another image, engine switches or server flags (e.g. r3-statepath:
GGML_SYCL_GET_2D=1, --ctx-checkpoint-tail, -lv 4). The summary adds the slot file's sha256 (phase 2) and the gaps between
"selected slot by LRU" and "launch_slot_" (the prompt-cache save on a conversation switch, phase 1).

Run it through the shared queue (it loads a model). Container is exactly `ae-run`, port 18295 on 127.0.0.1.
Synthetic text only. Every wait has a deadline.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ae.launch import server_argv  # noqa: E402
from ae.quality import SMOKE, check_smoke  # noqa: E402
from ae.rules import Rules  # noqa: E402

NAME, PORT = "ae-run", 18295
BASE = f"http://127.0.0.1:{PORT}"
MODEL_KEYS = {"27b": "Qwen3.8-27B-UD-Q4_K_XL-048b85", "flashnext": "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-061599"}
MODEL_KEY = MODEL_KEYS["27b"]
CACHECTL = os.path.expanduser("~/noevia-work/agents/b50-opus-s0-files/cachectl")
SPILL_DIR = ""          # --spill-dir (phase 4; host side, mounted at /spill)
P4_ARMS = ["ram2048", "ram8192", "disk"]   # --p4-arms
HEALTH_DEADLINE = 900
REQ_TIMEOUT = 1800
MIN_MEM_GB = 30
EXTRA: list[str] = []   # --extra, appended to every phase's server flags
MAX_TOKENS = 8          # --max-tokens for the measured requests ("Say hi." warm-ups stay at 4)


def memavail_gb() -> float:
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable:"):
            return round(int(ln.split()[1]) / 1048576, 2)
    return -1.0


def sh(argv, timeout=300):
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)


def rm_container():
    sh(["docker", "rm", "-f", NAME], 120)


# ---------------------------------------------------------------- server
class Server:
    def __init__(self, cfg, images, extra, logpath, mounts=()):
        self.cfg, self.images, self.extra, self.logpath, self.mounts = cfg, images, list(extra), logpath, list(mounts)
        self.proc = None

    def start(self):
        rm_container()
        argv = server_argv(self.cfg, self.images, NAME, PORT)
        i = argv.index("-v")
        for m in self.mounts:
            argv[i:i] = ["-v", m]
        argv += self.extra + EXTRA
        self.log = open(self.logpath, "wb")
        self.log.write((" ".join(argv) + "\n").encode())
        self.log.flush()
        self.proc = subprocess.Popen(argv, stdout=self.log, stderr=subprocess.STDOUT)
        t0, end = time.time(), time.time() + HEALTH_DEADLINE
        while time.time() < end:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited rc={self.proc.returncode}, see {self.logpath}")
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=5) as r:
                    if r.status == 200:
                        return round(time.time() - t0, 1)
            except Exception:
                pass
            time.sleep(3)
        raise RuntimeError(f"/health not ready in {HEALTH_DEADLINE}s")

    def stop(self):
        rm_container()
        if self.proc:
            try:
                self.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.log.close()
            self.proc = None

    def log_text(self):
        with open(self.logpath, "rb") as f:
            return f.read().decode("utf-8", "replace")


# ---------------------------------------------------------------- http
def post(path, body, timeout=REQ_TIMEOUT):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def tok_count(text) -> int:
    return len(post("/tokenize", {"content": text}, 120)["tokens"])


def chat(text, max_tokens=None, messages=None, full=False):
    """Stream one greedy chat request; returns TTFT (s, first non-empty delta), total s, server timings.
    messages replaces the single user turn `text`; full=True adds the whole output text."""
    max_tokens = max_tokens or MAX_TOKENS
    messages = messages or [{"role": "user", "content": text}]
    body = {"model": "x", "messages": messages, "stream": True, "temperature": 0,
            "top_k": 1, "max_tokens": max_tokens, "cache_prompt": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    ttft, timings, usage, out = None, {}, {}, ""
    with urllib.request.urlopen(req, timeout=REQ_TIMEOUT) as r:
        for raw in r:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data:") or ln == "data: [DONE]":
                continue
            d = json.loads(ln[5:])
            for ch in d.get("choices") or []:
                dl = ch.get("delta") or {}
                piece = (dl.get("content") or "") + (dl.get("reasoning_content") or "")
                if piece:
                    out += piece
                    if ttft is None:
                        ttft = time.time() - t0
            if d.get("timings"):
                timings = d["timings"]
            if d.get("usage"):
                usage = d["usage"]
    return {"ttft_s": round(ttft, 3) if ttft else None, "total_s": round(time.time() - t0, 3),
            "prompt_tokens": usage.get("prompt_tokens"), "prompt_n_evaluated": timings.get("prompt_n"),
            "cache_n": timings.get("cache_n"), "prompt_ms": timings.get("prompt_ms"),
            "prompt_per_s": round(timings["prompt_per_second"], 1) if timings.get("prompt_per_second") else None,
            "out": out[:40], "text_sha": hashlib.sha256(out.encode()).hexdigest()[:16], **({"text": out} if full else {})}


# ---------------------------------------------------------------- synthetic text
SUBJ = ["the regional office", "a small research team", "the night shift", "our logistics partner", "the committee",
        "an independent auditor", "the maintenance crew", "a visiting engineer", "the finance group", "the old library",
        "a local bakery", "the harbour authority", "the planning board", "a community garden", "the support desk"]
VERB = ["reviewed", "postponed", "rewrote", "approved", "questioned", "measured", "archived", "repaired", "summarised",
        "scheduled", "compared", "relocated", "inspected", "documented", "negotiated"]
OBJ = ["the quarterly schedule", "three draft proposals", "a backlog of requests", "the shared inventory list",
       "an unusual pattern in the logs", "the revised floor plan", "several overdue invoices", "the training handbook",
       "a stack of survey forms", "the delivery routes", "two competing budgets", "the weekend rota",
       "a set of calibration notes", "the supplier contract", "an updated safety checklist"]
TAIL = ["before the meeting on Tuesday", "while waiting for the weather to clear", "after a long discussion",
        "without any formal announcement", "because the old process kept failing", "in time for the audit",
        "although nobody had asked for it", "to keep the project on track", "once the numbers were confirmed",
        "as part of the yearly cleanup"]


def sentence(rng):
    return (f"{rng.choice(SUBJ).capitalize()} {rng.choice(VERB)} {rng.choice(OBJ)} {rng.choice(TAIL)}, "
            f"which took {rng.randint(2, 97)} minutes and {rng.randint(11, 989)} small adjustments.")


def make_text(target_tokens, seed):
    """Deterministic natural-ish text of ~target_tokens (server /tokenize calibrated, within 1.5%)."""
    rng = random.Random(seed)
    sents = [sentence(rng) for _ in range(40)]
    per = max(1.0, tok_count(" ".join(sents)) / len(sents))
    k = int(target_tokens / per)
    for _ in range(6):
        while len(sents) < k:
            sents.append(sentence(rng))
        text = " ".join(sents[:k])
        n = tok_count(text)
        if abs(n - target_tokens) <= max(8, 0.015 * target_tokens):
            return text
        k = max(1, int(k * target_tokens / n))
    return text


# ---------------------------------------------------------------- phases
def phase1(cfg, images, outdir):
    srv = Server(cfg, images, ["--cache-ram", "8192"], os.path.join(outdir, "server-p1-cache-ram.log"))
    res = {"flags": "--cache-ram 8192", "log": srv.logpath, "mem_before_gb": memavail_gb()}
    try:
        res["health_s"] = srv.start()
        res["mem_loaded_gb"] = memavail_gb()
        P = make_text(3600, 1)
        Q = make_text(3600, 2)
        S = make_text(50, 3)
        res["P_tokens"], res["suffix_tokens"] = tok_count(P), tok_count(S)
        chat("Say hi.", 4)  # warm kernels, unrelated tiny prompt
        res["cold"] = chat(P)
        res["repeat_same"] = chat(P)
        res["unrelated_Q"] = chat(Q)
        res["P_plus_suffix_after_Q"] = chat(P + "\n\n" + S)
        res["P_again_after_suffix"] = chat(P)
        res["smoke"] = smoke()
        res["mem_end_gb"] = memavail_gb()
        res["log_cache_lines"] = grep(srv.log_text(), r"prompt cache|cache state|updating prompt cache|cache size", 8)
        res["lru_switch_gaps_s"] = lru_gaps(srv.log_text())
    finally:
        srv.stop()
    return res


def phase2(cfg, images, outdir):
    slots = os.path.join(outdir, "slots")
    shutil.rmtree(slots, ignore_errors=True)
    os.makedirs(slots, exist_ok=True)
    os.chmod(slots, 0o777)
    mounts, extra = [f"{slots}:/slots"], ["--slot-save-path", "/slots"]
    res = {"flags": "--slot-save-path /slots (+ docker -v host:/slots)", "mem_before_gb": memavail_gb()}
    a = Server(cfg, images, extra, os.path.join(outdir, "server-p2a-build-save.log"), mounts)
    try:
        res["health_a_s"] = a.start()
        prefix = make_text(31000, 11)
        cont = "\n\nNow, in one short sentence, what is the first topic mentioned above?"
        res["prefix_tokens"] = tok_count(prefix)
        chat("Say hi.", 4)
        res["cold_prefill"] = chat(prefix + cont)
        t0 = time.time()
        res["save"] = post("/slots/0?action=save", {"filename": "prefix.bin"}, 900)
        res["save_s"] = round(time.time() - t0, 2)
        res["slot_file_mb"] = round(os.path.getsize(os.path.join(slots, "prefix.bin")) / 1048576, 1)
        res["slot_file_sha256"] = sha256_file(os.path.join(slots, "prefix.bin"))
        res["same_server_repeat"] = chat(prefix + cont)
    finally:
        a.stop()
    b = Server(cfg, images, extra, os.path.join(outdir, "server-p2b-restore.log"), mounts)
    try:
        res["health_b_s"] = b.start()
        chat("Say hi.", 4)
        t0 = time.time()
        res["restore"] = post("/slots/0?action=restore", {"filename": "prefix.bin"}, 900)
        res["restore_s"] = round(time.time() - t0, 2)
        res["after_restore_same_prompt"] = chat(prefix + cont)
        res["after_restore_new_question"] = chat(prefix + "\n\nNow list one verb used above.")
        res["mem_end_gb"] = memavail_gb()
        res["log_lines"] = grep(b.log_text(), r"restor|checkpoint|forcing full|memory_seq_rm", 8)
    finally:
        b.stop()
        # files are root-owned (container runs as root): remove them with a throw-away unnamed container
        sh(["docker", "run", "--rm", "--entrypoint", "/bin/sh", "-v", f"{slots}:/slots",
            images[cfg["image"]]["ref"], "-c", "rm -rf /slots/*"], 120)
        shutil.rmtree(slots, ignore_errors=True)
    return res


def phase3(cfg, images, outdir):
    srv = Server(cfg, images, ["--cache-reuse", "256"], os.path.join(outdir, "server-p3-cache-reuse.log"))
    res = {"flags": "--cache-reuse 256", "log": srv.logpath, "mem_before_gb": memavail_gb()}
    try:
        res["health_s"] = srv.start()
        head, tail = make_text(1500, 21), make_text(1500, 22)
        midA, midB = make_text(600, 23), make_text(450, 24)
        chat("Say hi.", 4)
        mark = len(srv.log_text())
        res["A_cold"] = chat(head + "\n\n" + midA + "\n\n" + tail)
        res["B_middle_differs"] = chat(head + "\n\n" + midB + "\n\n" + tail)
        new = srv.log_text()[mark:]
        res["log_reuse_lines"] = grep(new, r"reus|shift|forcing full|n_past|cache_reuse", 10)
        res["mem_end_gb"] = memavail_gb()
        res["log_support_lines"] = grep(srv.log_text(), r"cache_reuse|cache-reuse|context shift|ctx_shift", 4)
    finally:
        srv.stop()
    return res


def resident_pages(path):
    """(resident, total) 4 KiB pages of a file in the page cache (mincore over an untouched read-only mapping)."""
    import ctypes
    import mmap
    size = os.path.getsize(path)
    if size == 0:
        return 0, 0
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    pages = (size + 4095) // 4096
    vec = ctypes.create_string_buffer(pages)
    with open(path, "rb") as f:
        addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, f.fileno(), 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), "mmap")
        try:
            if libc.mincore(addr, size, vec) != 0:
                raise OSError(ctypes.get_errno(), "mincore")
        finally:
            libc.munmap(addr, size)
    return sum(b & 1 for b in vec.raw), pages


def spill_residency(d):
    out = []
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".spill"):
            r, n = resident_pages(os.path.join(d, fn))
            out.append({"file": fn, "mb": round(n * 4096 / 1048576, 1), "resident_pages": r, "pages": n})
    return out


def cpu_experts_residency(cfg):
    """cachectl residency (host) of the cpu_experts class; None for models without CPU experts."""
    if not cfg.get("n_cpu_moe"):
        return None
    gguf = os.path.join("/srv/noevia-models", cfg["gguf"])
    r = sh([CACHECTL, "residency", "--gguf", gguf, "--n-cpu-moe", str(cfg["n_cpu_moe"])], 300)
    try:
        c = json.loads(r.stdout.strip().splitlines()[-1])["classes"]["cpu_experts"]
        return {"resident": c["resident"], "bytes": c["bytes"], "frac": c["frac"]}
    except (ValueError, KeyError, IndexError):
        return {"error": (r.stderr or r.stdout)[-300:]}


def wait_spill_idle(srv, deadline_s=300):
    """Wait until the server log shows no spill write in flight: no new .tmp files and the .spill set stable."""
    end = time.time() + deadline_s
    last = None
    while time.time() < end:
        names = sorted(os.listdir(SPILL_DIR)) if os.path.isdir(SPILL_DIR) else []
        cur = (tuple(names), tuple(os.path.getsize(os.path.join(SPILL_DIR, n)) for n in names))
        if not any(n.endswith(".tmp") for n in names) and cur == last:
            return True
        last = cur
        time.sleep(2)
    return False


def phase4(cfg, images, outdir):
    """r3-spill p4: A (31K) -> B (3K) -> [A, reply, +50 tokens] on three servers (see the module doc)."""
    spill = SPILL_DIR or os.path.join(outdir, "spill")
    globals()["SPILL_DIR"] = spill
    tag = images[cfg["image"]]["ref"]

    def clean_spill():
        if os.path.isdir(spill):
            # files are root-owned (container runs as root): remove them with a throw-away unnamed container
            sh(["docker", "run", "--rm", "--network", "none", "--entrypoint", "/bin/sh", "-v", f"{spill}:/spill", tag,
                "-c", "rm -rf /spill/* /spill/.lock"], 120)
        shutil.rmtree(spill, ignore_errors=True)

    all_arms = {
        "ram2048": (["--cache-ram", "2048"], False),
        "ram8192": (["--cache-ram", "8192"], False),
        "disk": (["--cache-ram", "2048", "--cache-disk-dir", "/spill", "--cache-disk-mib", "16384"], True),
        # b50-lead 20:45Z: the RAM alternative from r4-plancache (bigger cache, fewer checkpoints)
        "ram12288ck4": (["--cache-ram", "12288", "--ctx-checkpoints", "4"], False),
    }
    arms = [(n, *all_arms[n]) for n in P4_ARMS]
    res = {"mem_before_gb": memavail_gb(), "spill_dir": spill, "arms": P4_ARMS}
    texts = {}
    for name, flags, disk in arms:
        clean_spill()
        mounts = []
        if disk:
            os.makedirs(spill, exist_ok=True)
            os.chmod(spill, 0o777)
            mounts = [f"{spill}:/spill"]
        srv = Server(cfg, images, flags, os.path.join(outdir, f"server-p4-{name}.log"), mounts)
        r = {"flags": " ".join(flags)}
        stop = threading.Event()
        mem_min = [memavail_gb()]

        def sample_mem():
            while not stop.wait(2):
                mem_min[0] = min(mem_min[0], memavail_gb())

        sampler = threading.Thread(target=sample_mem, daemon=True)
        sampler.start()
        try:
            r["health_s"] = srv.start()
            chat("Say hi.", 4)
            if not texts:
                texts["A"] = make_text(31000, 41)
                texts["B"] = make_text(3000, 42)
                texts["S"] = make_text(50, 43)
                res["A_tokens"], res["B_tokens"], res["S_tokens"] = (tok_count(texts[k]) for k in "ABS")
            if cfg.get("n_cpu_moe"):
                # same page-cache start for every arm: read the CPU experts in rank order (host cachectl prewarm)
                pw = sh([CACHECTL, "prewarm", "--gguf", os.path.join("/srv/noevia-models", cfg["gguf"]), "--rank",
                         os.path.join(ROOT, "state", "hotx", "flashnext-0300-hot.tsv"), "--n-cpu-moe",
                         str(cfg["n_cpu_moe"])], 900)
                r["prewarm_rc"] = pw.returncode
            r["cpu_experts_start"] = cpu_experts_residency(cfg)
            a = chat(texts["A"], 32, full=True)
            r["A_cold"] = {k: v for k, v in a.items() if k != "text"}
            r["B"] = chat(texts["B"])
            if disk:
                r["spill_idle"] = wait_spill_idle(srv)
                r["spill_files"] = spill_residency(spill)
            ret = chat(None, 64, messages=[{"role": "user", "content": texts["A"]},
                                           {"role": "assistant", "content": a["text"]},
                                           {"role": "user", "content": texts["S"]}], full=True)
            r["A_return"] = ret
            r["cpu_experts_end"] = cpu_experts_residency(cfg)
            if disk:
                r["spill_files_after_read"] = spill_residency(spill)
            if disk:
                r["smoke"] = smoke()
            log = srv.log_text()
            r["log_cache_lines"] = grep(log, r"disk tier|exceeds cache size|cache size limit|found better prompt|restor", 12)
            r["lru_switch_gaps_s"] = lru_gaps(log)
            r["mem_end_gb"] = memavail_gb()
        finally:
            srv.stop()
            stop.set()
            sampler.join(10)
            r["mem_min_gb"] = mem_min[0]
        res[name] = r
    clean_spill()

    def ttft(arm):
        return (res.get(arm, {}).get("A_return") or {}).get("ttft_s")

    def frac(arm, k):
        c = res.get(arm, {}).get(k)
        return c.get("frac") if isinstance(c, dict) else None

    def text(arm):
        return (res.get(arm, {}).get("A_return") or {}).get("text")

    v = {"mem_min_gb": {arm: res[arm].get("mem_min_gb") for arm, _, _ in arms}}
    # ram2048 re-prefills A: its return text is the fresh-prefill reference
    for arm in ("disk", "ram8192", "ram12288ck4"):
        if arm in res and ttft("ram2048") and ttft(arm):
            v[f"ttft_ratio_{arm}_vs_2048"] = round(ttft(arm) / ttft("ram2048"), 4)
            v[f"text_identical_{arm}_vs_fresh"] = text(arm) == text("ram2048")
    if "disk" not in res:
        res["verdict"] = v
        return res
    v["text_identical_disk_vs_8192"] = text("disk") == text("ram8192")
    files = res["disk"].get("spill_files") or []
    v["spill_written"] = bool(files)
    v["spill_resident_pages_after_write"] = sum(f["resident_pages"] for f in files)
    v["spill_resident_pages_after_read"] = sum(f["resident_pages"] for f in res["disk"].get("spill_files_after_read") or [])
    v["disk_read_logged"] = any("disk tier: read" in ln for ln in res["disk"].get("log_cache_lines", []))
    if frac("disk", "cpu_experts_end") is not None:
        v["cpu_experts_frac"] = {arm: [frac(arm, "cpu_experts_start"), frac(arm, "cpu_experts_end")] for arm, _, _ in arms}
        if frac("ram8192", "cpu_experts_end") is not None:
            v["cpu_experts_end_disk_minus_8192"] = round(frac("disk", "cpu_experts_end") - frac("ram8192", "cpu_experts_end"), 4)
    v["smoke_disk"] = (res["disk"].get("smoke") or {}).get("score")
    res["verdict"] = v
    return res


def smoke():
    """The 10 quality.SMOKE items as greedy chats (bench.py's request, but cache_prompt on so the checkpoints are used)."""
    score, answers = 0, []
    for i, (q, _) in enumerate(SMOKE):
        body = {"messages": [{"role": "user", "content": q}], "max_tokens": 384, "temperature": 0.0, "top_k": 1,
                "seed": 42, "cache_prompt": True, "top_p": 1.0, "min_p": 0.0,
                "chat_template_kwargs": {"enable_thinking": False}}
        try:
            a = (post("/v1/chat/completions", body, 600).get("choices") or [{}])[0].get("message", {}).get("content") or ""
        except (OSError, ValueError) as e:
            a = f"<error {e}>"
        ok = check_smoke(i, a)
        score += ok
        answers.append({"q": i, "ok": ok, "a": a[-120:]})
    return {"score": score, "answers": answers}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def log_s(ts):
    """llama log timestamp 'M.SS.mmm.uuu' -> seconds."""
    m, sec, ms, us = (int(x) for x in ts.split("."))
    return m * 60 + sec + ms / 1e3 + us / 1e6


def lru_gaps(text):
    """[n_tokens of the previous prompt, s from 'selected slot by LRU' to the next 'launch_slot_'] per request."""
    out, pend = [], None
    for ln in text.splitlines():
        m = re.match(r"(\d+\.\d+\.\d+\.\d+) .*selected slot by LRU, n_tokens = (\d+)", ln)
        if m:
            pend = (log_s(m.group(1)), int(m.group(2)))
            continue
        m = re.match(r"(\d+\.\d+\.\d+\.\d+) .*launch_slot_", ln)
        if m and pend:
            out.append([pend[1], round(log_s(m.group(1)) - pend[0], 3)])
            pend = None
    return out


def grep(text, pat, n):
    rx = re.compile(pat, re.I)
    out = [ln.strip()[:300] for ln in text.splitlines() if rx.search(ln)]
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="1,2,3")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "state", "cache-check"))
    ap.add_argument("--image", help="image ref instead of the measured-best config's")
    ap.add_argument("--env", action="append", default=[], help="K=V engine env, repeatable")
    ap.add_argument("--extra", default="", help="server flags appended to every phase")
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--model", choices=sorted(MODEL_KEYS), default="27b", help="measured-best config to run")
    ap.add_argument("--spill-dir", default="", help="phase 4: host directory for the disk tier (default OUTDIR/spill)")
    ap.add_argument("--p4-arms", default="ram2048,ram8192,disk", help="phase 4 arms (ram2048,ram8192,disk,ram12288ck4)")
    a = ap.parse_args()
    global MAX_TOKENS, MODEL_KEY, SPILL_DIR, P4_ARMS
    MAX_TOKENS = a.max_tokens
    MODEL_KEY = MODEL_KEYS[a.model]
    SPILL_DIR = a.spill_dir
    P4_ARMS = a.p4_arms.split(",")
    EXTRA[:] = a.extra.split()
    os.makedirs(a.outdir, exist_ok=True)
    rules = Rules.load(os.path.join(ROOT, "rules.json"))
    cfg = copy.deepcopy(rules.measured_best[MODEL_KEY]["config"])
    images = copy.deepcopy(rules.images)
    if a.image:
        images[cfg["image"]]["ref"] = a.image
    for kv in a.env:
        k, v = kv.split("=", 1)
        cfg.setdefault("env", {})[k] = v
    mem = memavail_gb()
    summary = {"config": cfg, "image": images[cfg["image"]]["ref"], "extra": EXTRA, "max_tokens": MAX_TOKENS,
               "mem_start_gb": mem, "outdir": a.outdir}
    if mem < MIN_MEM_GB:
        summary["error"] = f"refused: MemAvailable {mem} GB < {MIN_MEM_GB} GB"
        print(json.dumps(summary, indent=1))
        sys.exit(2)
    fns = {"1": ("cache_ram", phase1), "2": ("slot_save", phase2), "3": ("cache_reuse", phase3), "4": ("spill", phase4)}
    for p in a.phases.split(","):
        name, fn = fns[p]
        try:
            summary[name] = fn(cfg, images, a.outdir)
        except Exception as e:  # keep going; record
            summary[name] = {"error": repr(e)}
            rm_container()
        with open(os.path.join(a.outdir, "result.json"), "w") as f:
            json.dump(summary, f, indent=1)
    rm_container()
    summary["mem_end_gb"] = memavail_gb()
    with open(os.path.join(a.outdir, "result.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
