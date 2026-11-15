#!/usr/bin/env python3
"""Measure three cheap llama-server prompt-cache options on the 27B measured-best config (stdlib only).

  1. --cache-ram 8192      TTFT cold / repeat / P+50-token suffix after an unrelated prompt (host prompt cache)
  2. --slot-save-path      32K prefix: cold prefill, save slot 0, restart server, restore, continue (TTFT)
  3. --cache-reuse 256     does a prompt differing in the middle get KV-shift reuse? (server log + cache_n)
  f. --cache-ram 8192      10 short follow-up turns after one chat: TTFT, prompt batches, checkpoints per turn (-lv 4)

    python3 tools/cache-check.py [--phases 1,2,3,f] [--out state/cache-check/result.json]
        [--image REF] [--env K=V ...] [--extra "server flags"] [--max-tokens N]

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
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ae.launch import server_argv  # noqa: E402
from ae.quality import SMOKE, check_smoke  # noqa: E402
from ae.rules import Rules  # noqa: E402

NAME, PORT = "ae-run", 18295
BASE = f"http://127.0.0.1:{PORT}"
MODEL_KEY = "Qwen3.8-27B-UD-Q4_K_XL-048b85"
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


def chat(text, max_tokens=None):
    """Stream one greedy chat request; returns TTFT (s, first non-empty delta), total s, server timings."""
    max_tokens = max_tokens or MAX_TOKENS
    body = {"model": "x", "messages": [{"role": "user", "content": text}], "stream": True, "temperature": 0,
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
            "out": out[:40], "text_sha": hashlib.sha256(out.encode()).hexdigest()[:16]}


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


FOLLOW_UPS = [  # QA-named short follow-up turns, about 6 to 35 tokens each
    "QA-Tester: thanks, go on.",
    "QA-Tester: which team was mentioned first?",
    "QA-Tester: summarise that in five words.",
    "QA-Tester: now say the same thing again, but more formally and in a single sentence please.",
    "QA-Tester: ok.",
    "QA-Tester: how many minutes did the longest task take, according to the notes above? Just the number.",
    "QA-Tester: list two verbs from the text.",
    "QA-Tester: is that consistent with what you said before? Answer yes or no, then give a one-line reason and stop there.",
    "QA-Tester: shorter.",
    "QA-Tester: last question: which object appears most often in the notes, and roughly how many times does it appear?",
]


def phase_followups(cfg, images, outdir):
    """council r4 item 5 step 0: one ~600-token chat, then 10 short follow-up turns (6-35 tokens); per turn TTFT,
    prompt_n and, from the -lv 4 log slice, the prompt batches and the checkpoints created / restored."""
    srv = Server(cfg, images, ["--cache-ram", "8192"], os.path.join(outdir, "server-pf-followups.log"))
    res = {"flags": "--cache-ram 8192", "log": srv.logpath, "turns": []}
    try:
        res["health_s"] = srv.start()
        chat("Say hi.", 4)
        msgs = [{"role": "user", "content": "QA-Tester notes:\n" + make_text(600, 31) + "\n\nWhat is this about?"}]
        for i in range(len(FOLLOW_UPS) + 1):
            if i:
                msgs.append({"role": "user", "content": FOLLOW_UPS[i - 1]})
            mark = len(srv.log_text())
            r = chat_msgs(msgs, 32)
            time.sleep(0.5)
            new = srv.log_text()[mark:]
            r["user_tokens"] = tok_count(msgs[-1]["content"])
            r["prompt_batches"] = len(re.findall(r"main/do_checkpoint = ", new))
            r["ckpt_created"] = len(re.findall(r"created context checkpoint", new))
            r["ckpt_restored"] = len(re.findall(r"restored context checkpoint", new))
            res["turns"].append(r)
            msgs.append({"role": "assistant", "content": r.pop("full")})
        short = [t["ttft_s"] for t in res["turns"][1:] if t["ttft_s"]]
        res["followup_ttft_median_s"] = sorted(short)[len(short) // 2] if short else None
        # council r5 (opus-4 E8a): fresh 71- and 76-token prompts; the -lv 4 slice shows the batch split
        res["fresh"] = []
        for j, target in enumerate((71, 76, 71, 76)):
            text = sized_user_text(target, 40 + j)
            mark = len(srv.log_text())
            r = chat_msgs([{"role": "user", "content": text}], 16)
            time.sleep(0.5)
            new = srv.log_text()[mark:]
            r.pop("full")
            r["target_prompt_tokens"] = target
            r["prompt_batches"] = len(re.findall(r"main/do_checkpoint = ", new))
            r["log"] = grep(new, r"n_batch \(effective\)|main/do_checkpoint|checkpoint|memory_seq_rm|prompt eval time", 24)
            res["fresh"].append(r)
    finally:
        srv.stop()
    return res


def sized_user_text(target, seed):
    """A QA-named user message whose full chat-templated prompt is exactly `target` tokens (or the closest below)."""
    rng = random.Random(seed)
    words = ["QA-Tester:"] + [rng.choice(["note", "item", "list", "check", "value", "entry", "record", "line"])
                              for _ in range(200)]
    best = None
    for k in range(4, 200):
        text = " ".join(words[:k]) + "?"
        prompt = post("/apply-template", {"messages": [{"role": "user", "content": text}],
                                          "chat_template_kwargs": {"enable_thinking": False}}, 60)["prompt"]
        n = len(post("/tokenize", {"content": prompt, "add_special": True, "parse_special": True}, 60)["tokens"])
        if n > target:
            break
        best = text
        if n == target:
            break
    return best


def chat_msgs(messages, max_tokens):
    """chat() for a message list; also returns the full reply text."""
    body = {"model": "x", "messages": messages, "stream": True, "temperature": 0, "top_k": 1, "max_tokens": max_tokens,
            "cache_prompt": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    ttft, timings, out = None, {}, ""
    with urllib.request.urlopen(req, timeout=REQ_TIMEOUT) as r:
        for raw in r:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data:") or ln == "data: [DONE]":
                continue
            d = json.loads(ln[5:])
            for ch in d.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content") or ""
                if piece:
                    out += piece
                    if ttft is None:
                        ttft = time.time() - t0
            if d.get("timings"):
                timings = d["timings"]
    return {"ttft_s": round(ttft, 3) if ttft else None, "prompt_n": timings.get("prompt_n"),
            "cache_n": timings.get("cache_n"), "prompt_ms": timings.get("prompt_ms"),
            "text_sha": hashlib.sha256(out.encode()).hexdigest()[:16], "full": out}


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
    a = ap.parse_args()
    global MAX_TOKENS
    MAX_TOKENS = a.max_tokens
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
    fns = {"1": ("cache_ram", phase1), "2": ("slot_save", phase2), "3": ("cache_reuse", phase3),
           "f": ("followups", phase_followups)}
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
