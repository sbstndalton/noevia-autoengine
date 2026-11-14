"""Council r4 item 4, Flash-Next part: 24-turn QA chat replay, --ctx-checkpoints 32 (llama.cpp default) vs the plan's 6.

    python3 state/plancache/fnckpt.py run       (inside ONE evalq job)
    python3 state/plancache/fnckpt.py report

Base = the frozen Flash-Next config (048b plan + frozen.json: ncm 42, -ts 26,22, ctx 65536, --cache-ram 2048, 50g cgroup
and its docker args), the fnsweep harness pattern (r1-flagsweep-fn): per launch cachectl drop + prewarm (C1 rule 7),
then the measurement through runner.run_server_candidate (C1 record, memory watchdog, swap check, cleanup). Arms ABAB.
Per turn: server prompt_n / prompt_ms / decode t/s, the container cgroup's anon + file bytes and memory.events, and
cpu_experts residency (cachectl) at turns 1, 6, 12, 18 and 24. After turn 24: regenerate (same messages) and edit
(last user message changed). Results: state/plancache/fnckpt/<arm>.r<n>.json, report.md.
"""
from __future__ import annotations

import copy
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request

WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, WT)

from ae import bench, runner  # noqa: E402

CACHECTL = os.path.expanduser("~/noevia-work/agents/b50-opus-s0-files/cachectl")
FN = ("/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/"
      "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
RANK = os.path.join(WT, "state", "hotx", "flashnext-0300-hot.tsv")
OUT = os.path.join(WT, "state", "plancache", "fnckpt")
ARMS = [("ck32", ["--ctx-checkpoints", "32"]), ("ck6", ["--ctx-checkpoints", "6"])]
ROUNDS = 2
TURNS = 24
MAX_TOKENS = 160
RES_TURNS = (1, 6, 12, 18, 24)
CKPT_MIB = 112.610                 # one Flash-Next IQ3_XXS + MTP checkpoint (fit-off.r1 server.log:643)
LOG_KEYS = ("exceeds cache size", "created context checkpoint", "erasing old context checkpoint",
            "restored context checkpoint", "prompt cache", "failed to allocate", "GGML_ASSERT")
TOPICS = ["warehouse inventory", "bus timetable", "greenhouse sensors", "library loans", "bakery orders",
          "bike repair log", "school timetable", "water meter readings"]


def base_config() -> tuple[dict, dict]:
    with open(os.path.join(WT, "state", "iterations", "048b-live-flashnext", "plan.json")) as f:
        plan = json.load(f)
    with open(os.path.join(WT, "state", "live", "frozen.json")) as f:
        frozen = json.load(f)
    fz = frozen["models"]["flashnext"]
    cfg = copy.deepcopy(plan["models"][0]["config"])
    fl = fz["flags"]
    assert cfg["gguf"] == fz["gguf"] and str(cfg["n_cpu_moe"]) == fl[fl.index("--n-cpu-moe") + 1]
    cfg["ctx"] = int(fl[fl.index("-c") + 1])
    cfg["extra_args"] = ["--cache-ram", fl[fl.index("--cache-ram") + 1]]
    cfg["docker_args"] = list(fz.get("docker_args") or [])
    cfg["env"] = dict(fz.get("env") or {})
    images = dict(plan["engines"])
    assert images[cfg["image"]]["ref"] == frozen["image"]
    return cfg, images


def pre_run(out: str) -> dict:
    rec = {}
    for key, cmd, tmo in (("drop", [CACHECTL, "drop", "--gguf", FN], 300),
                          ("prewarm", [CACHECTL, "prewarm", "--gguf", FN, "--rank", RANK, "--n-cpu-moe", "42"], 600)):
        t0 = time.time()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=tmo)
            rec[key] = {"rc": r.returncode, "s": round(time.time() - t0, 1), "tail": (r.stdout + r.stderr)[-300:]}
        except subprocess.TimeoutExpired:
            rec[key] = {"rc": None, "s": tmo, "tail": "timeout"}
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
    return rec


def cgroup_dir() -> str | None:
    try:
        pid = subprocess.run(["docker", "inspect", "-f", "{{.State.Pid}}", runner.SERVER], capture_output=True,
                             text=True, timeout=30).stdout.strip()
        with open(f"/proc/{pid}/cgroup") as f:
            path = f.read().strip().split("::", 1)[1]
        return "/sys/fs/cgroup" + path
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return None


def mem_sample(cg: str | None) -> dict:
    if not cg:
        return {}
    out = {}
    try:
        with open(os.path.join(cg, "memory.stat")) as f:
            for ln in f:
                k, v = ln.split()
                if k in ("anon", "file", "shmem", "file_mapped"):
                    out[k] = int(v)
        with open(os.path.join(cg, "memory.events")) as f:
            out["events"] = {k: int(v) for k, v in (ln.split() for ln in f)}
        with open(os.path.join(cg, "memory.current")) as f:
            out["current"] = int(f.read())
    except OSError as e:
        out["error"] = str(e)
    with open("/proc/meminfo") as f:
        out["mem_available"] = int(next(x for x in f if x.startswith("MemAvailable:")).split()[1]) * 1024
    return out


def residency() -> float | None:
    try:
        r = subprocess.run([CACHECTL, "residency", "--gguf", FN, "--n-cpu-moe", "42", "--class", "cpu_experts"],
                           capture_output=True, text=True, timeout=120)
        return json.loads(r.stdout)["classes"]["cpu_experts"]["frac"]
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
        return None


def user_turn(i: int) -> str:
    return (f"QA test turn {i + 1}. Here are synthetic QA notes about {TOPICS[i % len(TOPICS)]}:\n"
            + bench.synth_text(180, 7700 + i)
            + f"\n\nIn two or three sentences, what is the most important point in these notes, and how does it relate "
              f"to what we discussed before?")


def chat(base: str, messages: list, timeout: float = 600) -> dict:
    body = {"messages": messages, "max_tokens": MAX_TOKENS, "temperature": 0.0, "top_k": 1, "seed": 42,
            "cache_prompt": True, "stream": False}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    t = d.get("timings") or {}
    msg = (d.get("choices") or [{}])[0].get("message") or {}
    return {"wall_s": round(time.time() - t0, 2), "prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"),
            "cache_n": t.get("cache_n"), "tg": t.get("predicted_per_second"), "predicted_n": t.get("predicted_n"),
            "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
            "content": msg.get("content") or "", "reasoning": (msg.get("reasoning_content") or "")[:400]}


def measure_session(base_url: str, log=print, tiered: bool = False, slow: bool = False, quick: bool = False) -> dict:
    res: dict = {"t_start": time.time(), "kind": "session", "loadavg_start": list(os.getloadavg())}
    cg = cgroup_dir()
    res["cgroup"] = cg
    res["mem_loaded"] = mem_sample(cg)
    res["residency_loaded"] = residency()
    msgs: list = []
    turns = []
    for i in range(TURNS):
        msgs.append({"role": "user", "content": user_turn(i)})
        r = chat(base_url, msgs)
        r["turn"] = i + 1
        r["mem"] = mem_sample(cg)
        if i + 1 in RES_TURNS:
            r["residency"] = residency()
        msgs.append({"role": "assistant", "content": r["content"]})
        turns.append({k: v for k, v in r.items() if k != "content"} | {"content": r["content"][:600]})
        log(f"turn {i + 1}: prompt {r['prompt_n']} tok {r['prompt_ms']} ms, tg {r['tg']}, anon "
            f"{(r['mem'].get('anon') or 0) / 2**20:.0f} MiB, residency {r.get('residency')}")
    res["turns"] = turns
    last_user = msgs[-2]
    hist = msgs[:-1]                                      # through turn 24's user message
    regen = chat(base_url, hist)
    res["regenerate"] = {k: v for k, v in regen.items() if k != "reasoning"} | {"same_text": regen["content"] == msgs[-1]["content"]}
    edited = msgs[:-2] + [{"role": "user", "content": last_user["content"] + " Answer in one sentence."}]
    edit = chat(base_url, edited)
    res["edit"] = {k: v for k, v in edit.items() if k != "reasoning"}
    res["mem_end"] = mem_sample(cg)
    res["residency_end"] = residency()
    log(f"regenerate: prompt {regen['prompt_n']} tok {regen['prompt_ms']} ms same {res['regenerate']['same_text']}; "
        f"edit: prompt {edit['prompt_n']} tok {edit['prompt_ms']} ms")
    res["t_end"] = time.time()
    return res


def run() -> None:
    os.makedirs(OUT, exist_ok=True)
    base, images = base_config()
    orig = bench.measure_openai
    for rnd in range(1, ROUNDS + 1):
        for arm, extra in ARMS:
            tag = f"{arm}.r{rnd}"
            out = os.path.join(OUT, tag + ".json")
            if os.path.exists(out):
                continue
            cfg = copy.deepcopy(base)
            cfg["extra_args"] = list(cfg["extra_args"]) + extra
            cdir = os.path.join(OUT, tag)
            os.makedirs(cdir, exist_ok=True)
            ok, why = runner.preflight(runner.Rules.load(os.path.join(WT, "rules.json")), 0.0)
            if not ok:
                runner.log(f"fnckpt {tag}: preflight failed: {why}; stopping")
                return
            pre = pre_run(os.path.join(cdir, "pre.json"))
            runner.log(f"fnckpt {tag}: drop rc {pre['drop']['rc']} prewarm rc {pre['prewarm']['rc']} {pre['prewarm']['s']} s;"
                       f" extra {cfg['extra_args']}")
            bench.measure_openai = measure_session
            try:
                res = runner.run_server_candidate(cfg, images, cdir, tiered=True)
            finally:
                bench.measure_openai = orig
            res.update(arm=arm, round=rnd, cfg=cfg, pre_state=pre)
            try:
                with open(os.path.join(cdir, "server.log"), errors="replace") as f:
                    slog = f.read()
            except OSError:
                slog = ""
            res["log_counts"] = {k: slog.count(k) for k in LOG_KEYS}
            res["log_lines"] = [ln[:240] for ln in slog.splitlines() if any(k in ln for k in LOG_KEYS)][-80:]
            with open(out, "w") as f:
                json.dump(res, f, indent=1, default=str)
            runner.log(f"fnckpt {tag}: error {res.get('error')} logs {res['log_counts']}")
    print(report())


# ---------------------------------------------------------------- report
def _load(tag: str) -> dict | None:
    p = os.path.join(OUT, tag + ".json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def summary(x: dict, n_ckpt: int) -> dict:
    t = x.get("turns") or []
    if len(t) < TURNS:
        return {"incomplete": len(t)}
    a1, a24 = t[0]["mem"].get("anon", 0), t[-1]["mem"].get("anon", 0)
    limit = n_ckpt * CKPT_MIB * 2**20 * 1.10
    r1, r24 = t[0].get("residency"), t[-1].get("residency")
    events = (x.get("mem_end") or {}).get("events") or {}
    return {"anon_growth_mib": round((a24 - a1) / 2**20, 1), "anon_limit_mib": round(limit / 2**20, 1),
            "anon_ok": a24 - a1 <= limit,
            "res_1": r1, "res_24": r24, "res_ok": None if r1 is None or r24 is None else abs(r24 - r1) <= 0.01,
            "tg_13_24": statistics.median(y["tg"] for y in t[12:] if y.get("tg")),
            "ttft_ms_median": statistics.median(y["prompt_ms"] for y in t if y.get("prompt_ms") is not None),
            "regen_ms": (x.get("regenerate") or {}).get("prompt_ms"), "regen_n": (x.get("regenerate") or {}).get("prompt_n"),
            "regen_same": (x.get("regenerate") or {}).get("same_text"),
            "edit_ms": (x.get("edit") or {}).get("prompt_ms"), "edit_n": (x.get("edit") or {}).get("prompt_n"),
            "min_avail_gb": round(min(y["mem"].get("mem_available", 0) for y in t) / 1e9, 1),
            "mem_high": events.get("high"), "mem_max": events.get("max"),
            "noisy": (x.get("c1") or {}).get("noisy"), "noise_cores": (x.get("c1") or {}).get("noise_cores"),
            "logs": x.get("log_counts"), "error": x.get("error")}


def report() -> str:
    L = ["# fnckpt: Flash-Next 24-turn QA session, --ctx-checkpoints 32 vs 6 (--cache-ram 2048)", ""]
    s = {}
    for rnd in range(1, ROUNDS + 1):
        for arm, extra in ARMS:
            x = _load(f"{arm}.r{rnd}")
            if not x:
                continue
            s[(arm, rnd)] = summary(x, int(extra[1]))
            L.append(f"- {arm} r{rnd}: {json.dumps(s[(arm, rnd)], default=str)}")
    L.append("")
    for rnd in range(1, ROUNDS + 1):
        a, b = s.get(("ck6", rnd)), s.get(("ck32", rnd))
        if a and b and "tg_13_24" in a and "tg_13_24" in b:
            L.append(f"r{rnd}: tg 13-24 ck6/ck32 {a['tg_13_24'] / b['tg_13_24'] - 1:+.1%}; regen ms {a['regen_ms']} vs "
                     f"{b['regen_ms']}; edit ms {a['edit_ms']} vs {b['edit_ms']}; anon growth {a['anon_growth_mib']} vs "
                     f"{b['anon_growth_mib']} MiB")
    txt = "\n".join(L)
    with open(os.path.join(OUT, "report.md"), "w") as f:
        f.write(txt + "\n")
    return txt


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        run()
    elif sys.argv[1:] == ["report"]:
        print(report())
    else:
        sys.exit(__doc__)
