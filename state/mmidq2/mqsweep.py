"""Council r3 item 3 (r3-mmidq2): copy of r2-topkmask's tksweep.py (276d4f5) for GGML_SYCL_MMID_Q2_0 0 vs 1.
Changes: output under state/mmidq2/; a "stats" measure (one ~4K prompt + short decode, GGML_SYCL_MMID_STATS=1,
step 0) with the mmid_stats lines summed per path; a "speed16" measure (the C1 speed measure, then one 16K prefill);
G2 texts of the 37-47-token prompts compared between the two switch-1 launches (report only).

    python3 state/mmidq2/mqsweep.py SPEC.json        (inside ONE evalq job)
    python3 state/mmidq2/mqsweep.py --report SPEC.json

SPEC: {"name", "rounds", "arms": [{"id", "measure": speed|ttft|long, "env": {}, "set": {}, "extra": [], "rounds": [1,2]}]}
Base = the frozen Flash-Next config (state/live/frozen.json "flashnext": 048b plan + ctx 65536, --cache-ram 2048, the
docker args). Every launch: cachectl drop + prewarm (C1 rule 7), then the arm's measurement through
runner.run_server_candidate (C1 record, memory watchdog, swap check, cleanup). Arms run in spec order, round by round
(A B C .. A B C), so each arm meets the baseline once per round: two interleaved pairs.
Results: state/mmidq2/<name>/<arm>.r<n>.json (a re-queued job resumes).
"""
from __future__ import annotations

import copy
import json
import os
import statistics
import subprocess
import sys
import time

WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, WT)

from ae import bench, runner  # noqa: E402
from ae.quality import SMOKE, check_smoke, compare_g2  # noqa: E402

CACHECTL = os.path.expanduser("~/noevia-work/agents/b50-opus-s0-files/cachectl")
FN = ("/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/"
      "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
RANK = os.path.join(WT, "state", "hotx", "flashnext-0300-hot.tsv")
TTFT_LENGTHS = [24, 32, 40, 48, 64, 96, 128, 192]
TTFT_REPS = 3
LONG_LENGTHS = [32000, 63000]


def base_config() -> tuple[dict, dict]:
    with open(os.path.join(WT, "state", "iterations", "048b-live-flashnext", "plan.json")) as f:
        plan = json.load(f)
    with open(os.path.join(WT, "state", "live", "frozen.json")) as f:
        fz = json.load(f)["models"]["flashnext"]
    cfg = copy.deepcopy(plan["models"][0]["config"])
    fl = fz["flags"]
    assert cfg["gguf"] == fz["gguf"] and str(cfg["n_cpu_moe"]) == fl[fl.index("--n-cpu-moe") + 1]
    cfg["ctx"] = int(fl[fl.index("-c") + 1])                        # 65536 live (048b measured 32768)
    cfg["extra_args"] = ["--cache-ram", fl[fl.index("--cache-ram") + 1]]
    cfg["docker_args"] = list(fz.get("docker_args") or [])
    cfg["env"] = dict(fz.get("env") or {})
    images = dict(plan["engines"])
    assert images[cfg["image"]]["ref"] == json.load(open(os.path.join(WT, "state", "live", "frozen.json")))["image"]
    return cfg, images


def arm_config(base: dict, arm: dict) -> dict:
    cfg = copy.deepcopy(base)
    cfg["env"].update({k: str(v) for k, v in (arm.get("env") or {}).items()})
    for k, v in (arm.get("set") or {}).items():
        cfg[k] = v
    cfg["extra_args"] = list(cfg["extra_args"]) + [str(x) for x in arm.get("extra") or []]
    return cfg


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


# ---------------------------------------------------------------- measurements (replace bench.measure_openai)
def _g2_smoke(c, res: dict, log) -> None:
    steps, ptoks, texts = [], [], []
    for p in bench.g2_prompts(24):
        r = c.chat_once(p, 32, top_logprobs=8)
        steps.append(r["steps"])
        ptoks.append(r.get("prompt_tokens"))
        texts.append(r["text"])
    res.update(g2_steps=steps, g2_prompt_tokens=ptoks, g2_texts=texts, g2_has_probs=any(s and s[0].get("top") for s in steps))
    log(f"G2: {len(steps)} prompts")
    score, answers = 0, []
    for i, (q, _) in enumerate(SMOKE):
        a = c.chat(q, max_tokens=384)
        ok = check_smoke(i, a)
        score += ok
        answers.append({"q": i, "ok": ok, "a": a[-300:]})
    res["smoke"] = {"score": score, "answers": answers}
    log(f"smoke {score}/10")


def _token_pool(c, n_tokens: int, seed: int) -> list[int]:
    words = max(64, int(n_tokens * 0.9))
    while True:
        ids = c._req("/tokenize", {"content": bench.synth_text(words, seed), "add_special": False}, timeout=600)["tokens"]
        if len(ids) >= n_tokens:
            return ids[:n_tokens]
        words = int(words * 1.3) + 16


def measure_ttft(base_url: str, log=print, tiered: bool = False, slow: bool = False, quick: bool = False) -> dict:
    c = bench.OpenAIClient(base_url)
    res: dict = {"t_start": time.time(), "kind": "ttft", "loadavg_start": list(os.getloadavg())}
    for i in range(3):
        c.chat_stream(bench.synth_text(40, 900 + i), 32, ignore_eos=True)
    pools = {(L, k): _token_pool(c, L, 20000 + 97 * L + k) for L in TTFT_LENGTHS for k in range(TTFT_REPS)}
    rows = []
    for k in range(TTFT_REPS):                 # reps outer, lengths inner: drift spreads over every length
        for L in TTFT_LENGTHS:
            body = {"prompt": pools[(L, k)], "n_predict": 1, "temperature": 0.0, "top_k": 1, "seed": 42,
                    "cache_prompt": False, "stream": False}
            t0 = time.time()
            r = c._req("/completion", body, timeout=300)
            wall = time.time() - t0
            t = r.get("timings") or {}
            rows.append({"len": L, "rep": k, "wall_ms": round(wall * 1000, 1), "prompt_ms": t.get("prompt_ms"),
                         "prompt_n": t.get("prompt_n")})
            log(f"ttft len {L} rep {k}: prompt {t.get('prompt_ms')} ms ({t.get('prompt_n')} tok), wall {wall * 1000:.0f} ms")
    res["ttft"] = rows
    res["ttft_median_ms"] = {str(L): statistics.median(x["prompt_ms"] for x in rows if x["len"] == L) for L in TTFT_LENGTHS}
    _g2_smoke(c, res, log)
    res["t_end"] = time.time()
    return res


def measure_long(base_url: str, log=print, tiered: bool = False, slow: bool = False, quick: bool = False) -> dict:
    c = bench.OpenAIClient(base_url, timeout=3600)
    res: dict = {"t_start": time.time(), "kind": "long", "loadavg_start": list(os.getloadavg())}
    for i in range(2):
        c.chat_stream(bench.synth_text(40, 900 + i), 32, ignore_eos=True)
    res["long"] = []
    for L in LONG_LENGTHS:
        ids = _token_pool(c, L, 31000 + L)
        body = {"prompt": ids, "n_predict": 64, "temperature": 0.0, "top_k": 1, "seed": 42,
                "cache_prompt": False, "stream": False, "n_probs": 1, "post_sampling_probs": False, "ignore_eos": True}
        t0 = time.time()
        r = c._req("/completion", body, timeout=3600)
        t = r.get("timings") or {}
        toks = [p.get("id") for p in r.get("completion_probabilities") or []]
        lps = [p.get("logprob") for p in r.get("completion_probabilities") or []]
        res["long"].append({"len": L, "wall_s": round(time.time() - t0, 1), "prompt_ms": t.get("prompt_ms"),
                            "prompt_n": t.get("prompt_n"), "tg": t.get("predicted_per_second"),
                            "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
                            "content": r.get("content"), "ids": toks, "logprobs": lps})
        log(f"long {L}: prompt {t.get('prompt_n')} tok {t.get('prompt_ms')} ms, decode {t.get('predicted_per_second')} t/s")
    res["t_end"] = time.time()
    return res


MEASURES = {"speed": None, "ttft": measure_ttft, "long": measure_long}

PP16_TOKENS = 16384


def measure_stats(base_url: str, log=print, tiered: bool = False, slow: bool = False, quick: bool = False) -> dict:
    """step 0: one ~4K prompt and 32 decode steps; the counts are in the server log (mmid_stats lines)"""
    c = bench.OpenAIClient(base_url, timeout=900)
    res: dict = {"t_start": time.time(), "kind": "stats", "loadavg_start": list(os.getloadavg())}
    ids = _token_pool(c, 4096, 41000)
    body = {"prompt": ids, "n_predict": 32, "temperature": 0.0, "top_k": 1, "seed": 42, "cache_prompt": False,
            "stream": False, "ignore_eos": True}
    r = c._req("/completion", body, timeout=900)
    t = r.get("timings") or {}
    res["stats_req"] = {"prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"),
                        "tg": t.get("predicted_per_second"), "content": r.get("content")}
    log(f"stats: prompt {t.get('prompt_n')} tok {t.get('prompt_ms')} ms")
    res["t_end"] = time.time()
    return res


def measure_speed16(base_url: str, log=print, tiered: bool = False, slow: bool = False, quick: bool = False) -> dict:
    """the C1 speed measure (pp @4K, decode short and @4K, G2, smoke), then one 16K prefill"""
    res = _ORIG_MEASURE(base_url, log=log, tiered=tiered, slow=slow, quick=quick)
    c = bench.OpenAIClient(base_url, timeout=1800)
    ids = _token_pool(c, PP16_TOKENS, 52000)
    body = {"prompt": ids, "n_predict": 1, "temperature": 0.0, "top_k": 1, "seed": 42, "cache_prompt": False,
            "stream": False}
    t0 = time.time()
    r = c._req("/completion", body, timeout=1800)
    t = r.get("timings") or {}
    res["pp16"] = t.get("prompt_per_second")
    res["pp16_n"] = t.get("prompt_n")
    res["pp16_wall_s"] = round(time.time() - t0, 1)
    log(f"pp16: {t.get('prompt_n')} tok at {t.get('prompt_per_second')} t/s")
    res["t_end"] = time.time()
    return res


_ORIG_MEASURE = bench.measure_openai
MEASURES["stats"] = measure_stats
MEASURES["speed16"] = measure_speed16


def mmid_stats_sum(slog: str) -> dict:
    """sum the mmid_stats lines per device, split into multi-token (prefill/verify) and single-token computes"""
    import re
    rx = re.compile(r"mmid_stats SYCL(\d+): mmvq (\d+) sched (\d+) grouped (\d+) loop (\d+) \(q2_0 (\d+)\) "
                    r"loop_mm (\d+) max_tokens (\d+)")
    out: dict = {}
    for m in rx.finditer(slog):
        dev, *v = (int(x) for x in m.groups())
        mt = v[-1]
        key = f"SYCL{dev}." + ("ge32" if mt >= 32 else "multi" if mt > 1 else "single")
        a = out.setdefault(key, {"computes": 0, "mmvq": 0, "sched": 0, "grouped": 0, "loop": 0, "loop_q2_0": 0,
                                 "loop_mm": 0, "max_tokens": 0})
        a["computes"] += 1
        for k, x in zip(("mmvq", "sched", "grouped", "loop", "loop_q2_0", "loop_mm"), v[:-1]):
            a[k] += x
        a["max_tokens"] = max(a["max_tokens"], mt)
    return out


def measure_fit(base_url: str, log=print, tiered: bool = False, slow: bool = False, quick: bool = False) -> dict:
    c = bench.OpenAIClient(base_url, timeout=600)
    res: dict = {"t_start": time.time(), "kind": "fit", "loadavg_start": list(os.getloadavg())}
    r = c.chat_stream(bench.synth_text(40, 900), 32, ignore_eos=True)
    res["fit_reply"] = str(r)[:300]
    log("fit: one short request done")
    res["t_end"] = time.time()
    return res


MEASURES["fit"] = measure_fit


def run(spec_path: str) -> None:
    global LONG_LENGTHS
    with open(spec_path) as f:
        spec = json.load(f)
    LONG_LENGTHS = list(spec.get("long_lengths") or LONG_LENGTHS)
    out_dir = os.path.join(WT, "state", "mmidq2", spec["name"])
    os.makedirs(out_dir, exist_ok=True)
    base, images = base_config()
    images.update(spec.get("images") or {})      # extra images an arm selects with set.image
    orig = bench.measure_openai
    for rnd in range(1, int(spec.get("rounds", 2)) + 1):
        for arm in spec["arms"]:
            if rnd not in arm.get("rounds", list(range(1, 99))):
                continue
            tag = f"{arm['id']}.r{rnd}"
            out = os.path.join(out_dir, tag + ".json")
            if os.path.exists(out):
                continue
            # step 0 (plan item 3): no Q2_0 calls on the per-expert loop at switch 0 -> nothing to gain, stop
            st = _load(out_dir, "stats-off.r1")
            if arm.get("measure") != "stats" and st is not None and \
                    sum(v.get("loop_q2_0", 0) for v in (st.get("mmid_stats") or {}).values()) == 0:
                runner.log(f"fnsweep {tag}: step 0 shows 0 Q2_0 per-expert-loop calls at switch 0; stopping")
                break
            cfg = arm_config(base, arm)
            cdir = os.path.join(out_dir, tag)
            os.makedirs(cdir, exist_ok=True)
            ok, why = runner.preflight(runner.Rules.load(os.path.join(WT, "rules.json")), 0.0)
            if not ok:
                runner.log(f"fnsweep {tag}: preflight failed: {why}; stopping")
                return
            t_wait = time.time()                     # lead 10:37Z: speed taken at 1-min load > 6 is noisy
            while os.getloadavg()[0] > 6 and time.time() - t_wait < 900:
                runner.log(f"fnsweep {tag}: load {os.getloadavg()[0]:.1f} > 6, waiting")
                time.sleep(30)
            pre = pre_run(os.path.join(cdir, "pre.json"))
            runner.log(f"fnsweep {spec['name']} {tag}: drop rc {pre['drop']['rc']} prewarm rc {pre['prewarm']['rc']} "
                       f"{pre['prewarm']['s']} s; env {arm.get('env')} set {arm.get('set')} extra {arm.get('extra')}")
            fn = MEASURES[arm.get("measure", "speed")]
            bench.measure_openai = fn or orig
            try:
                res = runner.run_server_candidate(cfg, images, cdir, tiered=True)
            finally:
                bench.measure_openai = orig
            res.update(arm=arm["id"], round=rnd, cfg=cfg, pre_state=pre)
            with open(os.path.join(cdir, "server.log"), errors="replace") as f:
                slog = f.read()
            res["log_counts"] = {k: slog.count(k) for k in ("GGML_SYCL_MMID_Q2_0: 1", "GGML_SYCL_MMID_STATS: 1",
                                                            "mmid_stats SYCL", "failed to allocate")}
            res["mmid_stats"] = mmid_stats_sum(slog)
            res["log_lines"] = [ln[:240] for ln in slog.splitlines()
                                if any(k in ln for k in ("compute buffer size", "failed to allocate",
                                                         "GGML_SYCL_MMID", "model buffer size"))][:80]
            with open(out, "w") as f:
                json.dump(res, f, indent=1, default=str)
            runner.log(f"fnsweep {tag}: error {res.get('error')} tg {res.get('tg')} @4K {res.get('tg_4k')} "
                       f"pp {res.get('pp')} acc {res.get('draft_acceptance')} smoke {(res.get('smoke') or {}).get('score')}")
    print(report(spec_path))


# ---------------------------------------------------------------- report
def _load(out_dir: str, tag: str) -> dict | None:
    p = os.path.join(out_dir, tag + ".json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def _f(v, nd=2):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "-"


def report(spec_path: str) -> str:
    with open(spec_path) as f:
        spec = json.load(f)
    out_dir = os.path.join(WT, "state", "mmidq2", spec["name"])
    R = int(spec.get("rounds", 2))
    base_id = spec.get("baseline", spec["arms"][0]["id"])
    L = [f"# fnsweep {spec['name']} (baseline {base_id})", ""]
    runs = {(a["id"], r): _load(out_dir, f"{a['id']}.r{r}") for a in spec["arms"] for r in range(1, R + 1)}
    b1, b2 = runs.get((base_id, 1)), runs.get((base_id, 2))
    if b1 and b2 and b1.get("g2_steps") and b2.get("g2_steps"):
        g = compare_g2(b1["g2_steps"], b2["g2_steps"])
        L.append(f"A/A (baseline r1 vs r2) G2: top1 {g['top1']:.3f} kl {g['kl_mean']:.4f} exact {g['exact_prompts']}/{g['prompts']}")
    for a in spec["arms"]:
        for r in range(1, R + 1):
            x = runs.get((a["id"], r))
            if not x:
                continue
            vs = a.get("vs", base_id)
            ref = runs.get((vs, r))
            q = ""
            if a["id"] != vs and ref and ref.get("g2_steps") and x.get("g2_steps"):
                g = compare_g2(ref["g2_steps"], x["g2_steps"])
                sel = [i for i, n in enumerate(x.get("g2_prompt_tokens") or []) if n and 32 <= n <= 120]
                gs = compare_g2([ref["g2_steps"][i] for i in sel], [x["g2_steps"][i] for i in sel]) if sel else None
                q = f" | G2 vs base: top1 {g['top1']:.3f} kl {g['kl_mean']:.4f}" + \
                    (f"; 32-120 tok ({len(sel)}): top1 {gs['top1']:.3f} kl {gs['kl_mean']:.4f}" if gs else "")
            c1 = x.get("c1") or {}
            L.append((f"  NOISY (noise_cores {c1.get('noise_cores')}) " if c1.get("noisy") else "") + f"- {a['id']} r{r}: err {str(x.get('error'))[:80] if x.get('error') else 'none'}; tg {_f(x.get('tg'))} "
                     f"@4K {_f(x.get('tg_4k'))} pp {_f(x.get('pp'), 1)} acc {_f(x.get('draft_acceptance'), 3)} "
                     f"smoke {(x.get('smoke') or {}).get('score')} load {_f((x.get('loadavg_start') or [None])[0], 1)} "
                     f"noise_cores {c1.get('noise_cores')} load_max {c1.get('load_max_window')} cache_unstable {c1.get('cache_unstable')} swap {x.get('swap_in_mb')} logs {x.get('log_counts')}{q}")
            if x.get("mmid_stats"):
                for k, v in sorted(x["mmid_stats"].items()):
                    L.append(f"    mmid_stats {k}: {v}")
            if x.get("stats_req"):
                L.append(f"    stats req: {x['stats_req'].get('prompt_n')} tok {x['stats_req'].get('prompt_ms')} ms")
            if x.get("pp16"):
                L.append(f"    pp16: {_f(x.get('pp16'), 1)} t/s over {x.get('pp16_n')} tok")
            if x.get("ttft_median_ms"):
                L.append("    ttft median prompt_ms: " + " ".join(f"{k}:{v:.0f}" for k, v in x["ttft_median_ms"].items()))
            for lr in x.get("long") or []:
                L.append(f"    long {lr['len']}: prompt {lr['prompt_n']} tok {_f(lr['prompt_ms'], 0)} ms, tg {_f(lr['tg'])}, "
                         f"acc {lr.get('draft_n_accepted')}/{lr.get('draft_n')}")
    # paired speed ratios vs baseline, per round
    for a in spec["arms"]:
        vs = a.get("vs", base_id)
        if a["id"] == vs or a["id"] == base_id:
            continue
        for metric in ("tg_4k", "tg", "pp", "pp16", "draft_acceptance"):
            pairs = []
            for r in range(1, R + 1):
                x, b = runs.get((a["id"], r)), runs.get((vs, r))
                if x and b and isinstance(x.get(metric), (int, float)) and isinstance(b.get(metric), (int, float)) and b[metric]:
                    pairs.append(x[metric] / b[metric] - 1 if metric != "draft_acceptance" else x[metric] - b[metric])
            if pairs:
                L.append(f"  {a['id']} {metric} vs base per round: " + ", ".join(f"{p * 100:+.1f}%" if metric != "draft_acceptance"
                                                                              else f"{p:+.3f}" for p in pairs))
        t_pairs = []
        for r in range(1, R + 1):
            x, b = runs.get((a["id"], r)), runs.get((vs, r))
            if x and b and x.get("ttft_median_ms") and b.get("ttft_median_ms"):
                t_pairs.append(" ".join(f"{k}:{x['ttft_median_ms'][k] / b['ttft_median_ms'][k] - 1:+.0%}" for k in x["ttft_median_ms"]))
        for r, t in enumerate(t_pairs, 1):
            L.append(f"  {a['id']} ttft vs base r{r}: {t}")
        for r in range(1, R + 1):
            x, b = runs.get((a["id"], r)), runs.get((vs, r))
            for lx, lb in zip((x or {}).get("long") or [], (b or {}).get("long") or []):
                n = min(len(lx["ids"]), len(lb["ids"]))
                agree = sum(p == q for p, q in zip(lx["ids"], lb["ids"]))
                pre = next((i for i in range(n) if lx["ids"][i] != lb["ids"][i]), n)
                L.append(f"  {a['id']} long {lx['len']} r{r} vs base: same top-1 {agree}/{n}, identical prefix {pre}")
    # report only (feeds r1 item 14): are the greedy G2 texts of the 37-47-token prompts identical between the
    # two fresh launches of each arm?
    for a in spec["arms"]:
        x1, x2 = runs.get((a["id"], 1)), runs.get((a["id"], 2))
        if not (x1 and x2 and x1.get("g2_texts") and x2.get("g2_texts")):
            continue
        sel = [i for i, n in enumerate(x1.get("g2_prompt_tokens") or []) if n and 37 <= n <= 47]
        same = sum(x1["g2_texts"][i] == x2["g2_texts"][i] for i in sel)
        L.append(f"  {a['id']} r1 vs r2 (two fresh launches), 37-47-token G2 prompts: identical text {same}/{len(sel)}")
    txt = "\n".join(L)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(txt + "\n")
    return txt


if __name__ == "__main__":
    if sys.argv[1] == "--report":
        print(report(sys.argv[2]))
    else:
        run(sys.argv[1])
