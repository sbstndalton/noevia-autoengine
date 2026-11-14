"""Council r2 item 1 (r2-fnalias): copy of r2-topkmask's tksweep.py (35915d8) for LLAMA_ALIAS_MERGE 0 vs 1.
Changes: output under state/fnalias/, an "ident" measure (the 24 G2 prompts, 256 greedy tokens each with top-8
logprobs; the report compares text and logprobs exactly, on all prompts and on the 37-47-token ones that 0517 showed
identical across launches), alias / buffer-size log lines.

    python3 state/fnalias/fasweep.py SPEC.json        (inside ONE evalq job)
    python3 state/fnalias/fasweep.py --report SPEC.json

SPEC: {"name", "rounds", "arms": [{"id", "measure": speed|ttft|long, "env": {}, "set": {}, "extra": [], "rounds": [1,2]}]}
Base = the frozen Flash-Next config (state/live/frozen.json "flashnext": 048b plan + ctx 65536, --cache-ram 2048, the
docker args). Every launch: cachectl drop + prewarm (C1 rule 7), then the arm's measurement through
runner.run_server_candidate (C1 record, memory watchdog, swap check, cleanup). Arms run in spec order, round by round
(A B C .. A B C), so each arm meets the baseline once per round: two interleaved pairs.
Results: state/fnalias/<name>/<arm>.r<n>.json (a re-queued job resumes).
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


def measure_fit(base_url: str, log=print, tiered: bool = False, slow: bool = False, quick: bool = False) -> dict:
    c = bench.OpenAIClient(base_url, timeout=600)
    res: dict = {"t_start": time.time(), "kind": "fit", "loadavg_start": list(os.getloadavg())}
    r = c.chat_stream(bench.synth_text(40, 900), 32, ignore_eos=True)
    res["fit_reply"] = str(r)[:300]
    log("fit: one short request done")
    res["t_end"] = time.time()
    return res


MEASURES["fit"] = measure_fit

IDENT_TOKENS = 256


def measure_ident(base_url: str, log=print, tiered: bool = False, slow: bool = False, quick: bool = False) -> dict:
    c = bench.OpenAIClient(base_url, timeout=1800)
    res: dict = {"t_start": time.time(), "kind": "ident", "loadavg_start": list(os.getloadavg())}
    rows = []
    for i, p in enumerate(bench.g2_prompts(24)):
        # 256 tokens only on the 37-47-token prompts (the ones 0517 showed identical across launches; queue rule li86)
        n_p = c.chat_once(p, 1).get("prompt_tokens") or 0
        if not 37 <= n_p <= 47:
            continue
        r = c.chat_once(p, IDENT_TOKENS, top_logprobs=8)
        rows.append({"i": i, "prompt_tokens": r.get("prompt_tokens"), "completion_tokens": r.get("completion_tokens"),
                     "text": r["text"], "steps": r["steps"]})
        log(f"ident {i}: {r.get('prompt_tokens')} prompt tok, {r.get('completion_tokens')} out")
    res["ident"] = rows
    res["t_end"] = time.time()
    return res


MEASURES["ident"] = measure_ident


def compare_ident(a: list, b: list, lo: int = 0, hi: int = 1 << 30) -> dict:
    by_i = {y["i"]: y for y in b}
    sel = [(x, by_i[x["i"]]) for x in a if x["i"] in by_i and x.get("prompt_tokens") and lo <= x["prompt_tokens"] <= hi]
    same_text = sum(x["text"] == y["text"] for x, y in sel)
    same_all = sum(x["text"] == y["text"] and x["steps"] == y["steps"] for x, y in sel)
    first_diff = []
    for x, y in sel:
        sx, sy = x["steps"] or [], y["steps"] or []
        first_diff.append(next((k for k in range(min(len(sx), len(sy))) if sx[k] != sy[k]), None if len(sx) == len(sy) else min(len(sx), len(sy))))
    return {"prompts": len(sel), "same_text": same_text, "same_text_and_logprobs": same_all,
            "first_diff_step": first_diff}


def run(spec_path: str) -> None:
    global LONG_LENGTHS
    with open(spec_path) as f:
        spec = json.load(f)
    LONG_LENGTHS = list(spec.get("long_lengths") or LONG_LENGTHS)
    out_dir = os.path.join(WT, "state", "fnalias", spec["name"])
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
            bench.measure_openai = fn or orig
            try:
                res = runner.run_server_candidate(cfg, images, cdir, tiered=True)
            finally:
                bench.measure_openai = orig
            res.update(arm=arm["id"], round=rnd, cfg=cfg, pre_state=pre)
            with open(os.path.join(cdir, "server.log"), errors="replace") as f:
                slog = f.read()
            res["log_counts"] = {k: slog.count(k) for k in ("LLAMA_ALIAS_MERGE: aliased", "failed to allocate")}
            res["log_lines"] = [ln[:240] for ln in slog.splitlines()
                                if any(k in ln for k in ("LLAMA_ALIAS_MERGE", "compute buffer size", "failed to allocate",
                                                         "model buffer size", "wrong number of tensors"))][:80]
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
    out_dir = os.path.join(WT, "state", "fnalias", spec["name"])
    R = int(spec.get("rounds", 2))
    base_id = spec.get("baseline", spec["arms"][0]["id"])
    L = [f"# fasweep {spec['name']} (baseline {base_id})", ""]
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
            # master c4e22a6: c1 judges noise by non-job CPU on cores 0-15; the loadavg rule only for older records
            noisy = c1["noisy"] if "noisy" in c1 else ld > 6
            why = f"noise {c1.get('noise_cores')} cores" if "noisy" in c1 else "load > 6"
            L.append((f"  NOISY ({why}) " if noisy else "") + f"- {a['id']} r{r}: err {str(x.get('error'))[:80] if x.get('error') else 'none'}; tg {_f(x.get('tg'))} "
                     f"@4K {_f(x.get('tg_4k'))} pp {_f(x.get('pp'), 1)} acc {_f(x.get('draft_acceptance'), 3)} "
                     f"smoke {(x.get('smoke') or {}).get('score')} load {_f((x.get('loadavg_start') or [None])[0], 1)} "
                     f"cache_unstable {c1.get('cache_unstable')} swap {x.get('swap_in_mb')} logs {x.get('log_counts')}{q}")
            if x.get("ttft_median_ms"):
                L.append("    ttft median prompt_ms: " + " ".join(f"{k}:{v:.0f}" for k, v in x["ttft_median_ms"].items()))
            for lr in x.get("long") or []:
                L.append(f"    long {lr['len']}: prompt {lr['prompt_n']} tok {_f(lr['prompt_ms'], 0)} ms, tg {_f(lr['tg'])}, "
                         f"acc {lr.get('draft_n_accepted')}/{lr.get('draft_n')}")
    # identity (ident arms): exact text and logprobs vs the arm's "vs"
    for a in spec["arms"]:
        if a.get("measure") != "ident" or "vs" not in a:
            continue
        for r in range(1, R + 1):
            x, b = runs.get((a["id"], r)), runs.get((a["vs"], r))
            if x and b and x.get("ident") and b.get("ident"):
                for lab, lo, hi in (("37-47 tok", 37, 47), ("all", 0, 1 << 30)):
                    g = compare_ident(b["ident"], x["ident"], lo, hi)
                    L.append(f"  IDENT {a['id']} vs {a['vs']} r{r} {lab}: text {g['same_text']}/{g['prompts']}, "
                             f"text+logprobs {g['same_text_and_logprobs']}/{g['prompts']}, first diff step {g['first_diff_step']}")
    # paired speed ratios vs baseline, per round
    for a in spec["arms"]:
        vs = a.get("vs", base_id)
        if a["id"] == vs or a["id"] == base_id:
            continue
        for metric in ("tg_4k", "tg", "pp", "draft_acceptance"):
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
