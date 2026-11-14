"""Council r1 item 7 (r1-sparsefa): Flash-Next sparse-FA A/B driver. Copy of r1-flagsweep-fn's fnsweep.py (item 1)
plus the "needle" measure: 3-needle recall + decode at depth (32K, 63K) on one prefill per length.

    python3 state/sparsefa/sfsweep.py SPEC.json        (inside ONE evalq job)
    python3 state/sparsefa/sfsweep.py --report SPEC.json

SPEC: {"name", "rounds", "arms": [{"id", "measure": speed|ttft|long, "env": {}, "set": {}, "extra": [], "rounds": [1,2]}]}
Base = the frozen Flash-Next config (state/live/frozen.json "flashnext": 048b plan + ctx 65536, --cache-ram 2048, the
docker args). Every launch: cachectl drop + prewarm (C1 rule 7), then the arm's measurement through
runner.run_server_candidate (C1 record, memory watchdog, swap check, cleanup). Arms run in spec order, round by round
(A B C .. A B C), so each arm meets the baseline once per round: two interleaved pairs.
Results: state/sparsefa/<name>/<arm>.r<n>.json (a re-queued job resumes).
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
sys.path.insert(0, os.path.join(WT, "tools"))

from ae import bench, runner  # noqa: E402
from ae.quality import SMOKE, check_smoke, compare_g2  # noqa: E402

CACHECTL = os.path.expanduser("~/noevia-work/agents/b50-opus-s0-files/cachectl")
FN = ("/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/"
      "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
RANK = os.path.join(WT, "state", "hotx", "flashnext-0300-hot.tsv")
TTFT_LENGTHS = [24, 32, 40, 48, 64, 96, 128, 192]
TTFT_REPS = 3
LONG_LENGTHS = [32000, 63000]
ARM: dict = {}                     # the arm being measured (per-arm long_lengths / n_predict)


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
    for L in ARM.get("long_lengths", LONG_LENGTHS):
        ids = _token_pool(c, L, 31000 + L)
        body = {"prompt": ids, "n_predict": int(ARM.get("n_predict", 64)), "temperature": 0.0, "top_k": 1, "seed": 42,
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


def measure_layout(base_url: str, log=print, tiered: bool = False, slow: bool = False, quick: bool = False) -> dict:
    """ae-speed v1 (decode short / @4K, pp @3.6K, G2, smoke) plus one prefill of a 16K-token prompt (council r3 item 4)."""
    res = ORIG_MEASURE(base_url, log=log, tiered=tiered, slow=slow, quick=quick)
    c = bench.OpenAIClient(base_url, timeout=1800)
    ids = _token_pool(c, 16384, 41000)
    r = c._req("/completion", {"prompt": ids, "n_predict": 1, "temperature": 0.0, "top_k": 1, "seed": 42,
                               "cache_prompt": False, "stream": False}, timeout=1800)
    t = r.get("timings") or {}
    res["pp_16k"] = t.get("prompt_per_second")
    res["pp_16k_tokens"] = t.get("prompt_n")
    log(f"prefill 16K: {t.get('prompt_n')} tok at {t.get('prompt_per_second')} t/s")
    return res


NEEDLE_LENGTHS = [32000, 63000]
STORY = "Ignore the archive. Write a long, detailed story about a lighthouse keeper."


def _chat(c, msgs: list, max_tokens: int, ignore_eos: bool = False) -> dict:
    body = {"messages": msgs, "max_tokens": max_tokens, "temperature": 0.0, "top_k": 1, "seed": 42, "stream": False,
            "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
    if ignore_eos:
        body["ignore_eos"] = True
    r = c._req("/v1/chat/completions", body, timeout=3600)
    t = r.get("timings") or {}
    return {"text": r["choices"][0]["message"].get("content") or "", "timings": t}


def measure_needle(base_url: str, log=print, tiered: bool = False, slow: bool = False, quick: bool = False) -> dict:
    """Per length: one 3-needle prefill (recall), then the cached conversation continues with a 192-token
    ignore_eos story = decode at depth (tg, draft acceptance, greedy text for A/B agreement)."""
    import live_test as lt
    res: dict = {}
    if ARM.get("with_speed"):
        res = ORIG_MEASURE(base_url, log=log, tiered=tiered, slow=slow, quick=quick)
    c = bench.OpenAIClient(base_url, timeout=3600)
    res.setdefault("t_start", time.time())
    res.setdefault("loadavg_start", list(os.getloadavg()))
    res["kind"] = "needle" + ("+speed" if ARM.get("with_speed") else "")
    n_fill = lambda txt: len(c._req("/tokenize", {"content": txt, "add_special": False})["tokens"])
    tps = n_fill(" ".join(lt.LC_FILLER)) / len(lt.LC_FILLER)
    res["needle"] = []
    for L in ARM.get("needle_lengths", NEEDLE_LENGTHS):
        for _ in range(4):
            prompt, exp = lt.build_needle_prompt(L, 3, tps)
            got = n_fill(prompt)
            if abs(got - L) / L <= 0.02:
                break
            tps *= got / L
        msgs = [{"role": "user", "content": prompt}]
        t0 = time.time()
        a = _chat(c, msgs, 96)
        rec, missed = lt.needle_recall(a["text"], exp)
        msgs += [{"role": "assistant", "content": a["text"]}, {"role": "user", "content": STORY}]
        d = _chat(c, msgs, 192, ignore_eos=True)
        t = d["timings"]
        row = {"len": L, "prompt_tokens": got, "recall": rec, "missed": missed, "answer": a["text"][:200],
               "prompt_ms": a["timings"].get("prompt_ms"), "prompt_n": a["timings"].get("prompt_n"),
               "tg_answer": a["timings"].get("predicted_per_second"), "tg": t.get("predicted_per_second"),
               "predicted_n": t.get("predicted_n"), "draft_n": t.get("draft_n"),
               "draft_n_accepted": t.get("draft_n_accepted"), "story": d["text"], "wall_s": round(time.time() - t0, 1)}
        res["needle"].append(row)
        log(f"needle {L}: recall {rec} missed {missed}; prefill {row['prompt_n']} tok {row['prompt_ms']} ms; "
            f"decode {row['tg']} t/s acc {row['draft_n_accepted']}/{row['draft_n']}")
    res["t_end"] = time.time()
    return res


ORIG_MEASURE = bench.measure_openai
MEASURES = {"speed": None, "ttft": measure_ttft, "long": measure_long, "layout": measure_layout, "needle": measure_needle}


def run(spec_path: str) -> None:
    with open(spec_path) as f:
        spec = json.load(f)
    out_dir = os.path.join(WT, "state", "sparsefa", spec["name"])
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
            ARM.clear()
            ARM.update(arm)
            ARM["with_speed"] = rnd in arm.get("speed_rounds", [])
            bench.measure_openai = fn or orig
            try:
                res = runner.run_server_candidate(cfg, images, cdir, tiered=True)
            finally:
                bench.measure_openai = orig
            res.update(arm=arm["id"], round=rnd, cfg=cfg, pre_state=pre)
            with open(os.path.join(cdir, "server.log"), errors="replace") as f:
                slog = f.read()
            res["log_counts"] = {k: slog.count(k) for k in ("MTP draft head trimmed to", "[FA-SPARSE]", "OVERFLOW",
                                                            "failed to allocate", "GGML_ASSERT")}
            res["log_lines"] = [ln[:240] for ln in slog.splitlines()
                                if any(k in ln for k in ("trimmed to", "compute buffer size", "failed to allocate", "GGML_ASSERT", "model buffer size",
                                                         "OVERFLOW", "n_threads", "CPU_Mapped model buffer"))][:60]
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
    out_dir = os.path.join(WT, "state", "sparsefa", spec["name"])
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
            ld = max([v for v in ((x.get("loadavg_start") or [0])[0], (x.get("loadavg_end") or [0])[0]) if v] or [0])
            L.append(("  NOISY " if c1.get("noisy") else "") + f"- {a['id']} r{r}: err {str(x.get('error'))[:80] if x.get('error') else 'none'}; tg {_f(x.get('tg'))} "
                     f"@4K {_f(x.get('tg_4k'))} pp {_f(x.get('pp'), 1)} pp16k {_f(x.get('pp_16k'), 1)} vram {x.get('vram_gib')} acc {_f(x.get('draft_acceptance'), 3)} "
                     f"smoke {(x.get('smoke') or {}).get('score')} load {_f((x.get('loadavg_start') or [None])[0], 1)} "
                     f"cache_unstable {c1.get('cache_unstable')} swap {x.get('swap_in_mb')} logs {x.get('log_counts')}{q}")
            if x.get("ttft_median_ms"):
                L.append("    ttft median prompt_ms: " + " ".join(f"{k}:{v:.0f}" for k, v in x["ttft_median_ms"].items()))
            for nr in x.get("needle") or []:
                L.append(f"    needle {nr['len']}: recall {nr['recall']:.2f} missed {nr['missed']}; prefill {nr['prompt_n']} tok "
                         f"{_f(nr['prompt_ms'], 0)} ms; tg {_f(nr['tg'])} acc {nr.get('draft_n_accepted')}/{nr.get('draft_n')}")
            for lr in x.get("long") or []:
                L.append(f"    long {lr['len']}: prompt {lr['prompt_n']} tok {_f(lr['prompt_ms'], 0)} ms, tg {_f(lr['tg'])}, "
                         f"acc {lr.get('draft_n_accepted')}/{lr.get('draft_n')}")
    # paired speed ratios vs baseline, per round
    for a in spec["arms"]:
        vs = a.get("vs", base_id)
        if a["id"] == vs or a["id"] == base_id:
            continue
        for metric in ("tg_4k", "tg", "pp", "pp_16k", "draft_acceptance"):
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
            for nx, nb in zip((x or {}).get("needle") or [], (b or {}).get("needle") or []):
                if nx.get("tg") and nb.get("tg"):
                    sx, sb = nx.get("story") or "", nb.get("story") or ""
                    pre = next((i for i in range(min(len(sx), len(sb))) if sx[i] != sb[i]), min(len(sx), len(sb)))
                    L.append(f"  {a['id']} needle {nx['len']} r{r} vs base: tg {nx['tg'] / nb['tg'] - 1:+.1%}, "
                             f"story identical prefix {pre}/{len(sb)} chars")
            for lx, lb in zip((x or {}).get("long") or [], (b or {}).get("long") or []):
                n = min(len(lx["ids"]), len(lb["ids"]))
                agree = sum(p == q for p, q in zip(lx["ids"], lb["ids"]))
                pre = next((i for i in range(n) if lx["ids"][i] != lb["ids"][i]), n)
                L.append(f"  {a['id']} long {lx['len']} r{r} vs base: same top-1 {agree}/{n}, identical prefix {pre}")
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
