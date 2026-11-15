#!/usr/bin/env python3
"""gemma-4-E4B as production serves it: production's image (upstream b11610 Vulkan) vs our SYCL master image (b50-cutover,
lead 02:37Z). evalq job only (b50 lock); test container ae-live on 127.0.0.1:18300, GPU1 only (production keeps GPU0).

  python3 tools/e4b_prod_compare.py run [--arms A,B,...] [--out state/e4bprod]
  python3 tools/e4b_prod_compare.py report [--out state/e4bprod]

Every arm runs the ROUTER exactly like noevia-inference-llama-1: its Config.Cmd (read live from docker inspect), a copy of
production's models.ini (sha256 recorded; the kvo arms drop `no-kv-offload` from [*] and the command line only), the
/models mount read-only, 32g/32g, 16 CPUs, the same env/tmpfs. Requests name the model like Noevia does, so the
cold request includes the router's model load (production's after-idle latency).
Arms (li99): A = production as is; Akv = KV on the GPU; Akv16 / Akvub = + f16 KV / ubatch 2048; B / Bkv = our SYCL
master on the same GGUF and config; A2 = A/A floor.
Per arm: cold TTFT, TTFT 32/128/1K (uncached, median of 3) + a cached 1K repeat, decode short (3 x 256), @4K (2 x, prefill
from the same requests), one @16K, G2 (8 prompts x 128 tokens, top-10 logprobs, greedy), the 10-item smoke.
Quality: each arm vs arm A with demo_quality's iq4nl criteria (top-1 >= 0.99, KL <= 0.005, no clear-winner divergence,
smoke >= A); A vs A2 and B vs B2 are the run-to-run floors. Synthetic/QA data only. stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from ae import bench                                       # noqa: E402
from ae.launch import render_gid                          # noqa: E402
from ae.quality import SMOKE, check_smoke, steps_from_completion  # noqa: E402
from demo_quality import compare_steps, host_state        # noqa: E402

NAME, PORT = "ae-live", 18300
BASE = f"http://127.0.0.1:{PORT}"
PROD = "noevia-inference-llama-1"
E4B = "gemma-4-E4B-it-qat-UD-Q4_K_XL"
MODEL = E4B                                         # the arm's model (run_arm sets it)
PROD_INI = "/srv/noevia-models/config/llamacpp/models.ini"
GPU1 = "/dev/dri/by-path/pci-0000:08:00.0-render"
_RULES = json.load(open(os.path.join(ROOT, "rules.json")))
IMAGES = {"vk": "noevia-embed:b11610-n5", "sycl": _RULES["images"]["ae-llama-master"]["ref"]}
# arm: (image, KV on the GPU, E4B section overrides). li99: (A) flags on production's own image first, (B) SYCL vs Vulkan
ARMS = {"A": ("vk", False, {}), "Akv": ("vk", True, {}), "B": ("sycl", False, {}), "Bkv": ("sycl", True, {}),
        "Akv16": ("vk", True, {"cache-type-k": "f16", "cache-type-v": "f16"}),
        "Akvub": ("vk", True, {"ubatch-size": "2048", "batch-size": "2048"}),
        "A2": ("vk", False, {}), "B2": ("sycl", False, {})}
ORDER = ["A", "Akv", "B", "Bkv", "Akv16", "Akvub", "A2"]
# job 0702 (proposed 04:25Z): quality vs a backend-neutral CPU reference, 24 G2 prompts; 4th element = options
F16 = {"cache-type-k": "f16", "cache-type-v": "f16"}
CPU_REF = {**F16, "device": "none", "mmproj-device": "none", "n-gpu-layers": "0", "threads": "16"}
ARMS.update({"C": ("vk", True, CPU_REF, {"gpu": False, "g2n": 24, "speed": "none", "long": True}),
             "A24": ("vk", False, {}, {"g2n": 24, "speed": "none"}),
             "Akv16q": ("vk", True, F16, {"g2n": 24, "speed": "none", "long": True, "needles": [14000]}),
             "Bkv24": ("sycl", True, {}, {"g2n": 24, "speed": "none", "long": True, "needles": [14000, 30000]}),
             "Bkv16": ("sycl", True, F16, {"g2n": 24, "speed": "quick", "long": True, "needles": [14000, 30000]}),
             # P1 scoping check: production CLI and [*] unchanged, only the E4B section turns KV offload back on
             "Asec": ("vk", False, {**F16, "no-kv-offload": "false"}, {"g2n": 0, "speed": "quick"})})
ORDER2 = ["C", "A24", "Akv16q", "Bkv24", "Bkv16", "Asec"]
# jobs 0703/0704 (manager li103 item 1): the other GPU-served models.ini entries on production's image, as-is vs KV on the
# GPU + f16 KV (CLI and [*] dropped AND the section set to false, so a model with its own `no-kv-offload = true` is covered too).
# The CPU-only entries (device = none) cannot put KV on a GPU and are not tested.
OTHER = {"q4b": "Qwen3.5-4B-UD-Q8_K_XL", "q9b": "Qwen3.5-9B-UD-Q4_K_XL", "g12": "gemma-4-12b-it-qat-q4_0",
         "g26v": "gemma-4-26B_q4_0-it-Vulkan", "q35v": "Qwen3.6-35B-A3B-UD-Q4_K_XL-Vulkan"}
for _k, _m in OTHER.items():
    ARMS[f"{_k}-A"] = ("vk", False, {}, {"model": _m, "g2n": 8, "speed": "quick"})
    ARMS[f"{_k}-kv16"] = ("vk", True, {**F16, "no-kv-offload": "false"}, {"model": _m, "g2n": 8, "speed": "quick"})
ORDER3 = [f"{k}-{v}" for k in OTHER for v in ("A", "kv16")]
JOB_BUDGET_S = 40 * 60          # no new arm after 40 min (evalq timeout 45 min)
G2_N, G2_TOK, SMOKE_TOK = 8, 128, 512


def sh(argv, timeout=120):
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)


def drop_kv_offload_off(ini: str) -> str:
    """Remove `no-kv-offload = true` from the [*] section only (KV then goes to the GPU, llama.cpp's default)."""
    out, sec = [], None
    for line in ini.splitlines(keepends=True):
        m = re.match(r"\s*\[(.+?)\]", line)
        if m:
            sec = m.group(1)
        if sec == "*" and re.match(r"\s*no-kv-offload\s*=", line):
            continue
        out.append(line)
    return "".join(out)


def set_model_keys(ini: str, section: str, kv: dict) -> str:
    """Set (replace or append) keys in one [section]; everything else stays byte-identical."""
    out, sec, done = [], None, set()
    lines = ini.splitlines(keepends=True)
    for i, line in enumerate(lines):
        m = re.match(r"\s*\[(.+?)\]", line)
        if m:
            if sec == section:
                out += [f"{k} = {v}\n" for k, v in kv.items() if k not in done]
                done |= set(kv)
            sec = m.group(1)
        km = re.match(r"\s*([A-Za-z0-9_-]+)\s*=", line)
        if sec == section and km and km.group(1) in kv:
            out.append(f"{km.group(1)} = {kv[km.group(1)]}\n")
            done.add(km.group(1))
            continue
        out.append(line)
    if sec == section:
        out += [f"{k} = {v}\n" for k, v in kv.items() if k not in done]
    return "".join(out)


def prod_cmd() -> list[str]:
    return json.loads(sh(["docker", "inspect", "-f", "{{json .Config.Cmd}}", PROD]).stdout)


def docker_argv(image: str, cmd: list[str], cfg_dir: str, cache_dir: str, gpu: bool = True) -> list[str]:
    gpu1 = os.path.realpath(GPU1)          # /dev/dri/renderD129; the by-path name has ':' which --device would split
    dev = ["--device", f"{gpu1}:/dev/dri/renderD128:rwm", "--group-add", render_gid()] if gpu else []
    return ["docker", "run", "-d", "--name", NAME] + dev + ["-p", f"127.0.0.1:{PORT}:8080",
            "-v", "/srv/noevia-models/models:/models:ro", "-v", f"{cfg_dir}:/config:ro", "-v", f"{cache_dir}:/cache",
            "-e", "LLAMA_CACHE=/cache", "-e", "XDG_CACHE_HOME=/tmp/cache", "--tmpfs", "/tmp:size=256m,mode=1777",
            "--memory=32g", "--memory-swap=32g", "--cpus=16", "--shm-size=64m",
            "--entrypoint", "/app/llama-server", image] + cmd


def post(path: str, body: dict, timeout: float = 900) -> dict:
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def chat_body(content: str, max_tokens: int, **kw) -> dict:
    b = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
         "temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "seed": 42, "cache_prompt": False,
         "chat_template_kwargs": {"enable_thinking": False}}
    b.update(kw)
    return b


def stream(content: str, max_tokens: int, timeout: float = 900, **kw) -> dict:
    """Wall-clock TTFT (first content or reasoning token) + server timings."""
    body = chat_body(content, max_tokens, stream=True, stream_options={"include_usage": True}, **kw)
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    t_first, usage, timings = None, {}, {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            try:
                ev = json.loads(line[5:].strip())
            except ValueError:
                continue
            usage = ev.get("usage") or usage
            timings = ev.get("timings") or timings
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if (d.get("content") or d.get("reasoning_content")) and t_first is None:
                    t_first = time.time()
    return {"ttft_s": round(t_first - t0, 3) if t_first else None, "wall_s": round(time.time() - t0, 3),
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "pp": timings.get("prompt_per_second"), "tg": timings.get("predicted_per_second"),
            "prompt_ms": timings.get("prompt_ms")}


def text_of(n_tokens: int, seed: int) -> str:
    return bench.synth_text(max(4, int(n_tokens / 1.3)), seed) + "\nIn one sentence, what is this text about?"


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 3) if xs else None


def measure_quick(log) -> dict:
    m = {"cold": stream(text_of(32, 11), 16, timeout=900)}
    rs = [stream(f"Write a long, detailed story about {t}.", 256, ignore_eos=True)
          for t in ("a lighthouse keeper", "a desert caravan", "a mountain observatory")]
    m["decode_short"] = {"tg": med([r["tg"] for r in rs]), "runs": rs}
    r = stream(text_of(4000, 7000), 256, ignore_eos=True)
    m["at4k"] = {"tg": r["tg"], "pp": r["pp"], "ttft_s": r["ttft_s"], "prompt_tokens": r["prompt_tokens"], "runs": [r]}
    log(f"quick: decode short {m['decode_short']['tg']}, @4K decode {r['tg']} prefill {r['pp']}")
    return m


def measure(log) -> dict:
    m: dict = {}
    t0 = time.time()
    m["cold"] = stream(text_of(32, 11), 16, timeout=900)             # router loads the model on this request
    m["cold"]["total_s"] = round(time.time() - t0, 2)
    log(f"cold first request {m['cold']}")
    for i in range(2):
        stream(text_of(40, 900 + i), 32)
    m["ttft"] = {}
    for n in (32, 128, 1024):
        rs = [stream(text_of(n, 100 + 10 * n + i), 16) for i in range(3)]
        m["ttft"][str(n)] = {"median_s": med([r["ttft_s"] for r in rs]), "prompt_tokens": rs[0]["prompt_tokens"],
                             "runs": rs}
        log(f"ttft {n}: {m['ttft'][str(n)]['median_s']} s ({rs[0]['prompt_tokens']} tok)")
    p = text_of(1024, 4242)
    stream(p, 8, cache_prompt=True)
    m["ttft_cached_1k"] = stream(p, 16, cache_prompt=True)
    log(f"ttft cached 1K: {m['ttft_cached_1k']['ttft_s']} s")
    rs = [stream(f"Write a long, detailed story about {t}.", 256, ignore_eos=True)
          for t in ("a lighthouse keeper", "a desert caravan", "a mountain observatory")]
    m["decode_short"] = {"tg": med([r["tg"] for r in rs]), "runs": rs}
    log(f"decode short: {m['decode_short']['tg']} t/s")
    rs = [stream(text_of(4000, 7000 + i), 256, ignore_eos=True) for i in range(2)]
    m["at4k"] = {"tg": med([r["tg"] for r in rs]), "pp": med([r["pp"] for r in rs]), "ttft_s": med([r["ttft_s"] for r in rs]),
                 "prompt_tokens": rs[0]["prompt_tokens"], "runs": rs}
    log(f"@4K: decode {m['at4k']['tg']} prefill {m['at4k']['pp']} ttft {m['at4k']['ttft_s']}")
    r = stream(text_of(16000, 7100), 128, ignore_eos=True, timeout=900)
    m["at16k"] = r
    log(f"@16K: {r}")
    return m


def g2(log, n: int = G2_N, n_tok: int = G2_TOK) -> dict:
    steps, toks = [], []
    for pr in bench.g2_prompts(24)[:n]:
        resp = post("/v1/chat/completions", chat_body(pr, n_tok, logprobs=True, top_logprobs=10, ignore_eos=True))
        st = steps_from_completion(resp)
        steps.append(st)
        toks.append([s["tok"] for s in st])
        if len(steps) % 8 == 0:
            log(f"  G2 {len(steps)}/{n}")                    # evalq idle watchdog (CPU reference arm is slow)
    log(f"G2 {len(steps)} prompts, {sum(len(s) for s in steps)} steps")
    return {"g2_steps": steps, "g2_tokens": toks}


def needles(log, n_tokens: int) -> dict:
    """One prompt, 3 QA codes at 25/50/75 %, one question for all three (absolute recall, not relative)."""
    codes = ["QA-4417-HERON", "QA-8052-MARTEN", "QA-2963-OSPREY"]
    hay = bench.synth_text(int(n_tokens / 1.3), 9191).split(". ")
    for k, c in zip((3, 2, 1), reversed(codes)):              # insert from the back so earlier offsets stay right
        hay.insert(len(hay) * k // 4, f"Note for QA-Tester: access code number {k} is {c}")
    q = ". ".join(hay) + ".\n\nQuestion: List the three access codes for QA-Tester mentioned above, in order. Answer with just the codes."
    t0 = time.time()
    r = post("/v1/chat/completions", chat_body(q, 64), timeout=900)
    ans = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    out = {"prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"), "found": [c in ans for c in codes],
           "answer": ans[:200], "secs": round(time.time() - t0, 1)}
    log(f"needles @{n_tokens}: {out['found']} ({out['prompt_tokens']} tok, {out['secs']} s)")
    return out


def smoke(log) -> dict:
    answers = []
    for q, _ in SMOKE:
        r = post("/v1/chat/completions", chat_body(q, SMOKE_TOK))
        answers.append(((r.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    score = sum(check_smoke(i, a) for i, a in enumerate(answers))
    log(f"smoke {score}/{len(SMOKE)}")
    return {"score": score, "answers": answers}


def run_arm(arm: str, out: str, log) -> dict:
    global MODEL
    img_key, kvo, over = ARMS[arm][:3]
    opt = ARMS[arm][3] if len(ARMS[arm]) > 3 else {}
    MODEL = opt.get("model", E4B)                  # request/section name for this arm
    ini = open(PROD_INI).read()
    cmd = prod_cmd()
    if over:
        ini = set_model_keys(ini, MODEL, over)
    if kvo:
        ini = drop_kv_offload_off(ini)
        cmd = [x for x in cmd if x != "--no-kv-offload"]
    cfg_dir = os.path.join(out, f"cfg-{arm}")
    cache_dir = os.path.join(out, "cache")
    os.makedirs(cfg_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    with open(os.path.join(cfg_dir, "models.ini"), "w") as f:
        f.write(ini)
    res = {"arm": arm, "model": MODEL, "image": IMAGES[img_key], "kv_offload": kvo, "overrides": over, "cmd": cmd, "host_before": host_state(),
           "prod_ini_sha256": hashlib.sha256(open(PROD_INI, "rb").read()).hexdigest(),
           "arm_ini_sha256": hashlib.sha256(ini.encode()).hexdigest()}
    argv = docker_argv(IMAGES[img_key], cmd, cfg_dir, cache_dir, gpu=opt.get("gpu", True))
    res["argv"] = argv
    sh(["docker", "rm", "-f", NAME])
    try:
        r = sh(argv)
        if r.returncode:
            raise RuntimeError("docker run failed: " + r.stderr[-500:])
        alive = lambda: sh(["docker", "inspect", "-f", "{{.State.Running}}", NAME]).stdout.strip() == "true"  # noqa: E731
        res["router_up_s"] = round(bench.Client(BASE).wait_healthy(300, alive), 1)
        sp = opt.get("speed", "full")
        if sp == "full":
            res["speed"] = measure(log)
        elif sp == "quick":
            res["speed_quick"] = measure_quick(log)
        if opt.get("g2n", G2_N):
            res.update(g2(log, opt.get("g2n", G2_N)))
        if opt.get("long"):                                   # 3 prompts x 512 greedy tokens (longer-generation check)
            res["g2long_steps"] = g2(log, 3, 512)["g2_steps"]
        res["needles"] = {str(n): needles(log, n) for n in opt.get("needles", [])}
        res["smoke"] = smoke(log)
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        log(f"{arm} ERROR {res['error']}")
    finally:
        lg = sh(["docker", "logs", NAME], timeout=60)
        text = lg.stdout + lg.stderr
        with open(os.path.join(out, f"server-{arm}.log"), "w") as f:
            f.write(text[-400000:])
        res["kv_lines"] = [l.strip()[:200] for l in text.splitlines() if re.search(r"KV buffer size|offloaded \d+/\d+ layers", l)][:12]
        res["spawn_args"] = [l.split("load:", 1)[1].strip() for l in text.splitlines() if re.search(r"srv +load: +-", l)][:80]
        sh(["docker", "rm", "-f", NAME])
        res["host_after"] = host_state()
    with open(os.path.join(out, f"{arm}.json"), "w") as f:
        json.dump(res, f)
    return res


def verdict(ref: dict, cand: dict) -> dict:
    g = compare_steps(ref["g2_steps"], cand["g2_steps"])
    rs, cs = ref.get("smoke", {}).get("score"), cand.get("smoke", {}).get("score")
    ch = {"top1": g["top1"] >= 0.99, "kl_mean": not math.isnan(g["kl_mean"]) and g["kl_mean"] <= 0.005,
          "divergences_near_tie": not g["clear_winner_divergences"], "smoke": rs is not None and cs is not None and cs >= rs}
    return {"top1": round(g["top1"], 4), "kl_mean": g["kl_mean"], "identical": f"{g['identical_prompts']}/{g['prompts']}",
            "clear_div": len(g["clear_winner_divergences"]), "smoke": f"{cs} vs {rs}", "checks": ch, "pass": all(ch.values())}


def report(out: str) -> str:
    arms = {a: json.load(open(os.path.join(out, f"{a}.json"))) for a in ORDER if os.path.exists(os.path.join(out, f"{a}.json"))}
    rows = ["| arm | image | KV | overrides | cold 1st req s | TTFT 32 / 128 / 1K s | cached 1K s | decode short | @4K decode | @4K prefill | @4K TTFT s | @16K prefill / decode | smoke |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a, r in arms.items():
        s = r.get("speed")
        if not s:
            rows.append(f"| {a} | {r['image']} | {'GPU' if r['kv_offload'] else 'CPU'} | {r.get('overrides')} | ERROR {r.get('error', '')[:80]} |||||||||")
            continue
        t = s["ttft"]
        rows.append(f"| {a} | {r['image'].split(':')[-1]} | {'GPU' if r['kv_offload'] else 'CPU'} | {r.get('overrides') or ''} | {s['cold']['total_s']} | "
                    f"{t['32']['median_s']} / {t['128']['median_s']} / {t['1024']['median_s']} | {s['ttft_cached_1k']['ttft_s']} | "
                    f"{s['decode_short']['tg']} | {s['at4k']['tg']} | {s['at4k']['pp']} | {s['at4k']['ttft_s']} | "
                    f"{s['at16k'].get('pp')} / {s['at16k'].get('tg')} | {r.get('smoke', {}).get('score')} |")
    rows += ["", "| quality | top-1 | KL mean | identical | clear-winner div | smoke | pass |", "|---|---|---|---|---|---|---|"]
    pairs = [("A", "A2"), ("B", "B2"), ("A", "Akv"), ("A", "Akv16"), ("A", "Akvub"), ("Akv", "Akvub"),
             ("A", "B"), ("A", "Bkv"), ("Akv", "Bkv"), ("B", "Bkv")]
    for ra, ca in pairs:
        if ra in arms and ca in arms and arms[ra].get("g2_steps") and arms[ca].get("g2_steps"):
            v = verdict(arms[ra], arms[ca])
            rows.append(f"| {ca} vs {ra} | {v['top1']} | {v['kl_mean']:.5f} | {v['identical']} | {v['clear_div']} | {v['smoke']} | {v['pass']} |")
    for a, r in arms.items():
        rows.append(f"\n{a} KV/offload log lines: " + "; ".join(r.get("kv_lines", [])[:4]))
    txt = "\n".join(rows)
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write(txt + "\n")
    return txt


def report2(out: str) -> str:
    """Job 0702: every GPU arm vs the CPU reference C (and A24), plus the quick speed rows and the P1 spawn-args check."""
    arms = {a: json.load(open(os.path.join(out, f"{a}.json"))) for a in ORDER2 if os.path.exists(os.path.join(out, f"{a}.json"))}
    rows = ["| arm vs ref | top-1 | KL mean | identical | clear-winner div | max dlogprob | smoke cand vs ref |", "|---|---|---|---|---|---|---|"]
    for ref in ("C", "A24"):
        for a in ("A24", "Akv16q", "Bkv24", "Bkv16"):
            if a != ref and ref in arms and a in arms and arms[ref].get("g2_steps") and arms[a].get("g2_steps"):
                g = compare_steps(arms[ref]["g2_steps"], arms[a]["g2_steps"])
                rows.append(f"| {a} vs {ref} | {g['top1']:.4f} | {g['kl_mean']:.5f} | {g['identical_prompts']}/{g['prompts']} | "
                            f"{len(g['clear_winner_divergences'])} | {g['max_dlogprob']:.3f} | "
                            f"{arms[a].get('smoke', {}).get('score')} vs {arms[ref].get('smoke', {}).get('score')} |")
    for ref in ("C",):
        for a in ("Akv16q", "Bkv24", "Bkv16"):
            if ref in arms and a in arms and arms[ref].get("g2long_steps") and arms[a].get("g2long_steps"):
                g = compare_steps(arms[ref]["g2long_steps"], arms[a]["g2long_steps"])
                rows.append(f"| {a} vs {ref} LONG 3x512 | {g['top1']:.4f} | {g['kl_mean']:.5f} | {g['identical_prompts']}/{g['prompts']} | "
                            f"{len(g['clear_winner_divergences'])} | {g['max_dlogprob']:.3f} | mean prefix {g['mean_prefix']:.0f} |")
    for a, r in arms.items():
        for n, nd in (r.get("needles") or {}).items():
            rows.append(f"\n{a} needles @{n}: {nd['found']} ({nd['prompt_tokens']} tok, {nd['secs']} s)")
        q = r.get("speed_quick")
        if q:
            rows.append(f"\n{a} quick speed: decode short {q['decode_short']['tg']}, @4K decode {q['at4k']['tg']} prefill {q['at4k']['pp']}")
        if r.get("error"):
            rows.append(f"\n{a} ERROR {r['error'][:200]}")
    sa = arms.get("Asec", {}).get("spawn_args", [])
    rows.append(f"\nAsec spawn args (P1 scoping): no-kv-offload flags = {[x for x in sa if 'kv-offload' in x]}")
    txt = "\n".join(rows)
    with open(os.path.join(out, "report2.md"), "w") as f:
        f.write(txt + "\n")
    return txt


def report3(out: str) -> str:
    """Jobs 0703/0704: per model, production as-is vs KV on the GPU + f16 KV (speed + quality vs as-is)."""
    rows = ["| model | arm | cold 1st req s | decode short | @4K decode | @4K prefill | @4K TTFT s | smoke | kv16 vs A: top-1 / KL / identical / clear-div |",
            "|---|---|---|---|---|---|---|---|---|"]
    for k, m in OTHER.items():
        got = {v: json.load(open(os.path.join(out, f"{k}-{v}.json"))) for v in ("A", "kv16") if os.path.exists(os.path.join(out, f"{k}-{v}.json"))}
        for v, r in got.items():
            q = r.get("speed_quick")
            qual = ""
            if v == "kv16" and "A" in got and got["A"].get("g2_steps") and r.get("g2_steps"):
                g = compare_steps(got["A"]["g2_steps"], r["g2_steps"])
                qual = f"{g['top1']:.4f} / {g['kl_mean']:.5f} / {g['identical_prompts']}/{g['prompts']} / {len(g['clear_winner_divergences'])}"
            if not q:
                rows.append(f"| {m} | {v} | ERROR {r.get('error', '')[:120]} |||||||")
                continue
            rows.append(f"| {m} | {v} | {q['cold'].get('wall_s')} | {q['decode_short']['tg']} | {q['at4k']['tg']} | {q['at4k']['pp']} | "
                        f"{q['at4k']['ttft_s']} | {r.get('smoke', {}).get('score')} | {qual} |")
    txt = "\n".join(rows)
    with open(os.path.join(out, "report3.md"), "w") as f:
        f.write(txt + "\n")
    return txt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "report", "report2", "report3"])
    ap.add_argument("--arms", default=",".join(ORDER))
    ap.add_argument("--out", default=os.path.join(ROOT, "state", "e4bprod"))
    a = ap.parse_args(argv)
    a.out = os.path.abspath(a.out)                 # docker -v needs absolute paths (a relative one is a named volume)
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "report":
        print(report(a.out))
        return 0
    if a.cmd == "report2":
        print(report2(a.out))
        return 0
    if a.cmd == "report3":
        print(report3(a.out))
        return 0
    t0 = time.time()
    results = []
    log = lambda s: print(time.strftime("%H:%M:%SZ", time.gmtime()), s, flush=True)  # noqa: E731
    for arm in a.arms.split(","):
        if time.time() - t0 > JOB_BUDGET_S:
            log(f"budget reached, skipping {arm}")
            continue
        if host_state()["memavail_gb"] < 20:
            log(f"MemAvailable < 20 GB, skipping {arm}")
            continue
        log(f"=== arm {arm} {ARMS[arm]}")
        results.append(run_arm(arm, a.out, log))
    sel = set(a.arms.split(","))
    print(report2(a.out) if sel <= set(ORDER2) else report3(a.out) if sel <= set(ORDER3) else report(a.out))
    ok = [r["arm"] for r in results if "error" not in r]
    log(f"arms measured: {ok or 'NONE'}")
    return 0 if ok else 1                    # every arm errored = nothing measured: fail the evalq job


if __name__ == "__main__":
    sys.exit(main())
