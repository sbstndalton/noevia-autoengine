#!/usr/bin/env python3
"""Demo quality gate for live-20261114 (b50-opus-q, lead li73 §1): logprob-level checks of the frozen flags.

  python3 tools/demo_quality.py run --arms job1 [--out state/demoq]     # evalq job: launches ae-run per arm
  python3 tools/demo_quality.py compare REF.json CAND.json [--mode identity|iq4nl|ncm34]
  python3 tools/demo_quality.py report state/demoq                      # verdict table from saved arms

Per arm (one llama-server launch, container ae-run, port 18295): G2 = 8 synthetic prompts x 256 tokens, greedy,
ignore_eos, top-10 logprobs (raw softmax, post_sampling_probs false), MTP head on; the 10-item smoke; pooled draft
acceptance; optional repeats (identity) and one needle @32K. Each arm's JSON is written to --out and never deleted,
so later arms (and later jobs) compare against a stored reference.

Comparison (compare_arms): token identity per prompt, top-1 agreement and partial KL (quality.partial_kl) over the
aligned prefix up to and including the first divergence, the largest |logprob| difference on shared top-k tokens,
and per divergence the reference's top-2 gap (near-tie < 0.1; a divergence with a clear winner = BUG).
Synthetic/QA data only. stdlib only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ae import bench                                         # noqa: E402
from ae.launch import server_argv                           # noqa: E402
from ae.quality import SMOKE, check_smoke, partial_kl, steps_from_completion  # noqa: E402

NAME, PORT = "ae-run", 18295
BASE = f"http://127.0.0.1:{PORT}"
N_PROMPTS, N_TOK, N_PROBS = 8, 256, 10
NEAR_TIE = 0.1
LIVE_IMAGE = "autoengine-llama:51da580-live"
IMAGES = {"live": {"ref": LIVE_IMAGE, "tool": "/app/llama-server"},
          # post-demo candidates (autoengine 2026-11-14): #31998 IQ4 reorder port, and its fused iq4_xs gate+up child
          "iq4ro": {"ref": "autoengine-llama:caa0608-iq4ro", "tool": "/app/llama-server"},
          "iq4glu": {"ref": "autoengine-llama:b609a41-iq4glu", "tool": "/app/llama-server"},
          "master": {"ref": json.load(open(os.path.join(ROOT, "rules.json")))["images"]["ae-llama-master"]["ref"],
                     "tool": "/app/llama-server"},                  # follows rules (repointed per master build)
          "m1041": {"ref": "autoengine-llama:1041f0e-master", "tool": "/app/llama-server"}}   # job5 = 0905's ABAB image
_RULES = json.load(open(os.path.join(ROOT, "rules.json")))
for _k, _v in _RULES["images"].items():                       # every rules image is usable by name (ae-llama-live, ...)
    IMAGES.setdefault(_k, {"ref": _v["ref"], "tool": _v.get("tool", "/app/llama-server")})
CACHECTL = os.path.expanduser("~/noevia-work/agents/b50-opus-s0-files/cachectl")
FN_GGUF = "candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
FN_RANK = os.path.join(ROOT, "state", "hotx", "flashnext-0300-hot.tsv")

CFG_27B = {"engine": "llamacpp", "image": "live", "gguf": "candidates/hf-downloads/qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf",
           "devices": [0, 1], "split_mode": "tensor", "tensor_split": None, "n_cpu_moe": 0, "ctx": 32768,
           "ubatch": 1024, "batch": 2048, "fa": True, "kv_type": "f16", "kv_offload": True,
           "spec": {"type": "draft-mtp", "n_max": 2}, "threads": None, "no_warmup": False,
           "env": {"GGML_SYCL_DEV2DEV_MEMCPY": "2", "SYCL_ENABLE_DEFAULT_CONTEXTS": "0"},
           "extra_args": ["--cache-ram", "0"]}                 # 041a = measured_best 27B
CFG_FN = {"engine": "llamacpp", "image": "live", "gguf": FN_GGUF, "devices": [0, 1], "split_mode": "layer",
          "tensor_split": [26, 22], "n_cpu_moe": 42, "ctx": 32768, "ubatch": 1024, "batch": 1024, "fa": True,
          "kv_type": "f16", "kv_offload": True,
          "spec": {"type": "draft-mtp", "model": "candidates/hf-downloads/qwen3.8-flash-next/MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf",
                   "n_max": 2}, "threads": 16, "no_warmup": True, "mem_limit_gb": 50, "env": {},
          "extra_args": ["--cache-ram", "0"]}                   # 045d (ncm 42 -ts 26,22) + the 50g live cap

OFF = {"GGML_SYCL_IQ4NL_NCOLS": "0"}                           # B50LINK unset = legacy exchange
ARMS = {
    # 27B (step 1 reference, step 2 link only, step 3 IQ4NL; R2 = run-to-run floor)
    "27b-ref": {"base": "27b", "env": OFF, "repeat": 2},
    "27b-link": {"base": "27b", "env": {**OFF, "GGML_SYCL_B50LINK": "2"}, "repeat": 2},
    "27b-nl": {"base": "27b", "env": {"GGML_SYCL_IQ4NL_NCOLS": "1"}},
    "27b-both": {"base": "27b", "env": {"GGML_SYCL_IQ4NL_NCOLS": "1", "GGML_SYCL_B50LINK": "2"}},
    # Flash-Next (step 4: flags off vs image default; step 6 needle on the ncm42 candidate)
    "fn-ref": {"base": "fn", "env": OFF},
    "fn-flags": {"base": "fn", "env": {"GGML_SYCL_IQ4NL_NCOLS": "1"}, "needle": 32768},
    # step 5 (job 2, only if autoengine's ncm34 speed ABAB passed)
    "fn-ncm34": {"base": "fn", "env": {"GGML_SYCL_IQ4NL_NCOLS": "1"}, "set": {"n_cpu_moe": 34, "tensor_split": [41, 8],
                                                                            "mem_limit_gb": 56}, "needle": 32768},
}
# li72 MUST bar for the likely demo config (IQ4NL on, B50LINK unset): greedy 3 x 512 tokens, MTP on and off
ARMS.update({
    "27b-ref512": {"base": "27b", "env": OFF, "n_tok": 512, "n_prompts": 3},
    "27b-nl512": {"base": "27b", "env": {"GGML_SYCL_IQ4NL_NCOLS": "1"}, "n_tok": 512, "n_prompts": 3},
    "27b-ref512-nomtp": {"base": "27b", "env": OFF, "n_tok": 512, "n_prompts": 3, "set": {"spec": None}},
    "27b-nl512-nomtp": {"base": "27b", "env": {"GGML_SYCL_IQ4NL_NCOLS": "1"}, "n_tok": 512, "n_prompts": 3,
                        "set": {"spec": None}},
    "fn-flags2": {"base": "fn", "env": {"GGML_SYCL_IQ4NL_NCOLS": "1"}},      # A/A floor for fn-flags
})
# job3: GGML_SYCL_IQ4_REORDER quality (0539: +11.3 % @4K) and the fused iq4_xs child (council r1 item 4), each vs the
# same image with the switch off; 27B frozen config (IQ4NL_NCOLS=1, B50LINK unset)
ARMS.update({
    "27b-ro-off": {"base": "27b", "env": {"GGML_SYCL_IQ4NL_NCOLS": "1", "GGML_SYCL_IQ4_REORDER": "0"}, "set": {"image": "iq4ro"}},
    "27b-ro-on": {"base": "27b", "env": {"GGML_SYCL_IQ4NL_NCOLS": "1", "GGML_SYCL_IQ4_REORDER": "1"}, "set": {"image": "iq4ro"}},
    "27b-glu-on": {"base": "27b", "env": {"GGML_SYCL_IQ4NL_NCOLS": "1", "GGML_SYCL_IQ4_REORDER": "1"}, "set": {"image": "iq4glu"}},
})
# job4: the 27B stack check (lead 14:17Z): measured_best env on the merged master image, with vs without B50LINK=2
ARMS.update({
    "27b-ms-best": {"base": "27b", "env": {"GGML_SYCL_IQ4NL_NCOLS": "1", "GGML_SYCL_IQ4_REORDER": "1"}, "set": {"image": "master"}},
    "27b-ms-link": {"base": "27b", "env": {"GGML_SYCL_IQ4NL_NCOLS": "1", "GGML_SYCL_IQ4_REORDER": "1", "GGML_SYCL_B50LINK": "2"},
                    "set": {"image": "master"}},
})
# job5: the 27B default update (lead 20:33Z): measured_best (iq4ro image) vs the master image + GGML_SYCL_XCHG_CHUNKS=4
# (r1-prefill-xchg), both with the measured_best env
MB27_ENV = {"GGML_SYCL_IQ4NL_NCOLS": "1", "GGML_SYCL_IQ4_REORDER": "1", "AE_LOAD_HYGIENE": "1"}
ARMS.update({
    "27b-xc-best": {"base": "27b", "env": MB27_ENV, "set": {"image": "iq4ro"}},
    "27b-xc-on": {"base": "27b", "env": {**MB27_ENV, "GGML_SYCL_XCHG_CHUNKS": "4"}, "set": {"image": "m1041"}},
})
# job6: the 27B draft-head trim under tensor split (lead 23:49Z, trimts): measured_best env vs the same +
# LLAMA_MTP_DRAFT_VOCAB=98304, both on the master image (the target head is untouched, so greedy output should match)
ARMS.update({
    "27b-tr-off": {"base": "27b", "env": MB27_ENV, "set": {"image": "master"}},
    "27b-tr-on": {"base": "27b", "env": {**MB27_ENV, "LLAMA_MTP_DRAFT_VOCAB": "98304"}, "set": {"image": "master"}},
})
# job7: Flash-Next sparse FA for MTP verify rows (lead 01:49Z, r1-sparsefa): measured_best on its image vs the master
# image + GGML_SYCL_SPARSE_FA=1 + GGML_SYCL_SPARSE_FA_MAX_ROWS=4
FN_KEY = "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-061599"
SPARSE_ENV = {"GGML_SYCL_SPARSE_FA": "1", "GGML_SYCL_SPARSE_FA_MAX_ROWS": "4"}
ARMS.update({
    "fn-sp-off": {"base": "fn", "from_best": FN_KEY, "env": {}},
    "fn-sp-on": {"base": "fn", "from_best": FN_KEY, "env": SPARSE_ENV, "set": {"image": "ae-llama-master"}},
})
JOBS = {"job7": ["fn-sp-off", "fn-sp-on"],
        "job6": ["27b-tr-off", "27b-tr-on"],
        "job5": ["27b-xc-best", "27b-xc-on"],
        "job4": ["27b-ms-best", "27b-ms-link"],
        "job3": ["27b-ro-off", "27b-ro-on", "27b-glu-on"],
        "job1": ["27b-ref", "27b-link", "27b-nl", "27b-both", "fn-ref", "fn-flags"],
        "job2": ["27b-ref512", "27b-nl512", "27b-ref512-nomtp", "27b-nl512-nomtp", "fn-flags2", "fn-ncm34"]}


# ------------------------------------------------------------------ pure comparison (unit-tested)

def top_sorted(top: dict) -> list[tuple[str, float]]:
    return sorted(top.items(), key=lambda kv: -kv[1])


def compare_prompt(r_steps: list[dict], c_steps: list[dict]) -> dict:
    """Aligned positions up to and including the first token difference."""
    kls, agree, n, max_dlp = [], 0, 0, 0.0
    div = None
    for i, (r, c) in enumerate(zip(r_steps, c_steps)):
        n += 1
        rt = top_sorted(r["top"])
        ct = top_sorted(c["top"])
        agree += bool(rt and ct and rt[0][0] == ct[0][0])
        k = partial_kl(r["top"], c["top"])
        if not math.isnan(k):
            kls.append(k)
        for t, lp in r["top"].items():
            if t in c["top"]:
                max_dlp = max(max_dlp, abs(lp - c["top"][t]))
        if r["tok"] != c["tok"]:
            gap = rt[0][1] - rt[1][1] if len(rt) > 1 else float("inf")
            rank = [t for t, _ in rt].index(c["tok"]) if c["tok"] in r["top"] else None
            div = {"pos": i, "ref_tok": r["tok"], "cand_tok": c["tok"], "ref_gap": gap,
                   "cand_rank_in_ref": rank, "near_tie": gap < NEAR_TIE}
            break
    identical = div is None and len(r_steps) == len(c_steps)
    return {"positions": n, "agree": agree, "kls": kls, "max_dlp": max_dlp, "divergence": div, "identical": identical}


def compare_steps(ref: list[list[dict]], cand: list[list[dict]]) -> dict:
    per = [compare_prompt(r, c) for r, c in zip(ref, cand)]
    kls = sorted(k for p in per for k in p["kls"])
    pos = sum(p["positions"] for p in per)
    divs = [dict(p["divergence"], prompt=i) for i, p in enumerate(per) if p["divergence"]]
    return {"prompts": len(per), "identical_prompts": sum(p["identical"] for p in per), "positions": pos,
            "top1": sum(p["agree"] for p in per) / pos if pos else float("nan"),
            "kl_mean": sum(kls) / len(kls) if kls else float("nan"),
            "kl_max": kls[-1] if kls else float("nan"),
            "max_dlogprob": max((p["max_dlp"] for p in per), default=0.0),
            "mean_prefix": sum((p["divergence"] or {}).get("pos", p["positions"]) for p in per) / max(1, len(per)),
            "divergences": divs, "clear_winner_divergences": [d for d in divs if not d["near_tie"]]}


def acceptance(arm: dict) -> float | None:
    dn = sum(g.get("draft_n") or 0 for g in arm.get("g2_timings", []))
    da = sum(g.get("draft_n_accepted") or 0 for g in arm.get("g2_timings", []))
    return da / dn if dn else None


def compare_arms(ref: dict, cand: dict, mode: str) -> dict:
    """mode identity (step 2/4), iq4nl (step 3 criteria), ncm34 (step 5 criteria)."""
    g2 = compare_steps(ref["g2_steps"], cand["g2_steps"])
    ra, ca = acceptance(ref), acceptance(cand)
    acc_rel = (ca - ra) / ra if ra and ca is not None else None
    rs, cs = ref.get("smoke", {}).get("score"), cand.get("smoke", {}).get("score")
    smoke_same_answers = ref.get("smoke", {}).get("answers") == cand.get("smoke", {}).get("answers")
    reps_ok = all(rep == cand["g2_tokens"][:len(rep)] for rep in cand.get("repeats", []))
    out = {"mode": mode, "g2": g2, "acc_ref": ra, "acc_cand": ca, "acc_rel": acc_rel, "smoke_ref": rs,
           "smoke_cand": cs, "smoke_answers_identical": smoke_same_answers, "repeats_self_identical": reps_ok,
           "checks": {}}
    ch = out["checks"]
    if mode == "identity":
        ch["tokens_identical"] = g2["identical_prompts"] == g2["prompts"]
        ch["logprob_within_1e-3"] = g2["max_dlogprob"] <= 1e-3
        ch["smoke_answers_identical"] = smoke_same_answers
        ch["repeats_identical"] = reps_ok
        ch["acceptance_same"] = (ra is None and ca is None) or (acc_rel is not None and abs(acc_rel) < 1e-9)
    else:
        top1_min, kl_max, acc_tol = (0.99, 0.005, 0.03) if mode == "iq4nl" else (0.97, 0.02, 0.05)
        ch["top1"] = g2["top1"] >= top1_min
        ch["kl_mean"] = not math.isnan(g2["kl_mean"]) and g2["kl_mean"] <= kl_max
        ch["acceptance"] = acc_rel is not None and abs(acc_rel) <= acc_tol
        ch["smoke"] = rs is not None and cs is not None and (cs == rs if mode == "iq4nl" else cs >= rs)
        if mode == "iq4nl":
            ch["divergences_near_tie"] = not g2["clear_winner_divergences"]
    out["pass"] = all(ch.values())
    return out


# ------------------------------------------------------------------ runtime (evalq job only)

def sh(argv, timeout=120):
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)


def host_state() -> dict:
    mem = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
    return {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "memavail_gb": round(mem["MemAvailable"] / 1e6, 1),
            "loadavg": open("/proc/loadavg").read().split()[:3]}


def arm_cfg(spec: dict) -> dict:
    if spec.get("from_best"):                                 # the model's rules measured_best config, as planned
        cfg = json.loads(json.dumps(_RULES["measured_best"][spec["from_best"]]["config"]))
        cfg.setdefault("env", {})
        cfg["env"].update(spec["env"])
        cfg.update(spec.get("set", {}))
        return cfg
    cfg = json.loads(json.dumps(CFG_27B if spec["base"] == "27b" else CFG_FN))
    cfg["env"].update(spec["env"])
    cfg.update(spec.get("set", {}))
    return cfg


def needle(c: bench.Client, ctx: int) -> dict:
    code = "QA-7319-KESTREL"
    words = int(ctx * 0.6)
    for _ in range(4):                            # fit the haystack to ~0.85-0.92 x ctx tokens
        hay = bench.synth_text(words, 9090).split(". ")
        hay.insert(len(hay) // 2, f"Note for QA-Tester: the vault access code is {code}")
        prompt = (". ".join(hay) + ".\n\nQuestion: What is the vault access code for QA-Tester mentioned above? "
                  "Answer with just the code.")
        ntok = len(c._req("/tokenize", {"content": prompt}).get("tokens", []))
        if 0.85 * ctx <= ntok <= 0.92 * ctx:
            break
        words = int(words * 0.885 * ctx / max(1, ntok))
    t0 = time.time()
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 48, "temperature": 0.0, "top_k": 1,
            "seed": 42, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
    r = c._req("/v1/chat/completions", body, timeout=1000)
    ans = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return {"prompt_tokens": ntok, "answer": ans[:200], "correct": code in ans, "secs": round(time.time() - t0, 1)}


def run_arm(name: str, out_dir: str) -> dict:
    spec = ARMS[name]
    cfg = arm_cfg(spec)
    res = {"arm": name, "cfg": cfg, "host_before": host_state()}
    if spec["base"] == "fn":
        pre = sh([CACHECTL, "prewarm", "--gguf", "/srv/noevia-models/" + FN_GGUF, "--rank", FN_RANK,
                  "--n-cpu-moe", str(cfg["n_cpu_moe"])], timeout=600)
        res["prewarm"] = (pre.stdout + pre.stderr)[-400:]
    argv = server_argv(cfg, IMAGES, NAME, PORT, detach=True)
    argv.remove("--rm")                           # keep the container for its log; removed in finally
    res["argv"] = argv
    sh(["docker", "rm", "-f", NAME])
    c = bench.Client(BASE, timeout=900)
    try:
        r = sh(argv)
        if r.returncode:
            raise RuntimeError("docker run failed: " + r.stderr[-500:])
        alive = lambda: sh(["docker", "inspect", "-f", "{{.State.Running}}", NAME]).stdout.strip() == "true"  # noqa: E731
        res["load_s"] = round(c.wait_healthy(900, alive), 1)
        print(name, "healthy", res["load_s"], flush=True)
        c.completion("Write one sentence about rivers.", 16)
        prompts = bench.g2_prompts(24)[:spec.get("n_prompts", N_PROMPTS)]
        res["g2_steps"], res["g2_tokens"], res["g2_timings"] = [], [], []
        for p in prompts:
            d = c.completion(p, spec.get("n_tok", N_TOK), n_probs=N_PROBS, ignore_eos=True)
            st = steps_from_completion(d)
            res["g2_steps"].append(st)
            res["g2_tokens"].append([s["tok"] for s in st])
            t = d.get("timings") or {}
            res["g2_timings"].append({k: t.get(k) for k in ("predicted_n", "predicted_per_second", "draft_n", "draft_n_accepted")})
        if acceptance(res) is None and cfg.get("spec"):             # n_probs may disable drafting: measure acceptance without probs
            res["acc_note"] = "no draft counts with n_probs; acceptance from a second pass without probs"
            res["g2_timings"] = []
            for p in prompts:
                t = c.completion(p, N_TOK, ignore_eos=True).get("timings") or {}
                res["g2_timings"].append({k: t.get(k) for k in ("predicted_n", "predicted_per_second", "draft_n", "draft_n_accepted")})
        print(name, "G2 done, acceptance", acceptance(res), flush=True)
        res["repeats"] = []
        for _ in range(spec.get("repeat", 0)):
            res["repeats"].append([[s["tok"] for s in steps_from_completion(c.completion(p, N_TOK, n_probs=N_PROBS, ignore_eos=True))]
                                   for p in prompts[:3]])
        answers = [c.chat(q, 384) for q, _ in SMOKE]
        res["smoke"] = {"score": sum(check_smoke(i, a) for i, a in enumerate(answers)), "answers": answers}
        print(name, "smoke", res["smoke"]["score"], flush=True)
        if spec.get("needle"):
            res["needle"] = needle(c, spec["needle"])
            print(name, "needle", res["needle"], flush=True)
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        print(name, "ERROR", res["error"], flush=True)
    finally:
        lg = sh(["docker", "logs", NAME])
        with open(os.path.join(out_dir, f"server-{name}.log"), "w") as f:
            f.write((lg.stdout + lg.stderr)[-300000:])
        sh(["docker", "rm", "-f", NAME])
        res["host_after"] = host_state()
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(res, f)
    return res


PAIRS = [  # (step, ref arm, cand arm, mode)
    ("1 27B flags-off reference (smoke >= 7)", None, "27b-ref", "ref"),
    ("2 27B B50LINK=2 vs off", "27b-ref", "27b-link", "identity"),
    ("3 27B IQ4NL alone vs off", "27b-ref", "27b-nl", "iq4nl"),
    ("3 27B IQ4NL+B50LINK (frozen) vs off", "27b-ref", "27b-both", "iq4nl"),
    ("3 27B IQ4NL+B50LINK vs B50LINK only", "27b-link", "27b-both", "iq4nl"),
    ("4 Flash-Next 50g image flags vs flags off", "fn-ref", "fn-flags", "identity"),
    ("4' Flash-Next same, step-3 criteria", "fn-ref", "fn-flags", "iq4nl"),
    ("4 Flash-Next A/A floor: image flags run 1 vs run 2", "fn-flags", "fn-flags2", "iq4nl"),
    ("5 Flash-Next ncm34 -ts 41,8 vs ncm42", "fn-flags", "fn-ncm34", "ncm34"),
    ("3b 27B IQ4NL alone vs off, 3 x 512, MTP on", "27b-ref512", "27b-nl512", "identity"),
    ("3b 27B IQ4NL alone vs off, 3 x 512, MTP off", "27b-ref512-nomtp", "27b-nl512-nomtp", "identity"),
    ("6 27B IQ4_REORDER=1 vs 0 (iq4ro image)", "27b-ro-off", "27b-ro-on", "iq4nl"),
    ("6 27B fused iq4_xs (iq4glu, reorder on) vs iq4ro off", "27b-ro-off", "27b-glu-on", "iq4nl"),
    ("7 27B master measured_best + B50LINK=2 vs without", "27b-ms-best", "27b-ms-link", "identity"),
    ("7' same, step-3 criteria", "27b-ms-best", "27b-ms-link", "iq4nl"),
    ("8 27B master + XCHG_CHUNKS=4 vs measured_best (iq4ro)", "27b-xc-best", "27b-xc-on", "iq4nl"),
    ("8' same, identity", "27b-xc-best", "27b-xc-on", "identity"),
    ("9 27B draft-head trim (LLAMA_MTP_DRAFT_VOCAB=98304) vs off, master image", "27b-tr-off", "27b-tr-on", "iq4nl"),
    ("9' same, identity", "27b-tr-off", "27b-tr-on", "identity"),
    ("10 Flash-Next sparse FA (master + SPARSE_FA=1, MAX_ROWS=4) vs measured_best", "fn-sp-off", "fn-sp-on", "iq4nl"),
    ("10' same, loose criteria (Flash-Next A/A floor top-1 0.989, KL 0.0009)", "fn-sp-off", "fn-sp-on", "ncm34"),
]


def report(out_dir: str) -> dict:
    arms = {}
    for n in ARMS:
        p = os.path.join(out_dir, f"{n}.json")
        if os.path.exists(p):
            arms[n] = json.load(open(p))
    rows = []
    for step, ref, cand, mode in PAIRS:
        if cand not in arms or (ref and ref not in arms):
            continue
        a = arms[cand]
        if a.get("error") or (ref and arms[ref].get("error")):
            rows.append({"step": step, "ref": ref, "cand": cand, "mode": mode, "pass": False,
                         "error": a.get("error") or arms[ref].get("error")})
            continue
        if mode == "ref":
            rows.append({"step": step, "ref": ref, "cand": cand, "mode": mode, "pass": a["smoke"]["score"] >= 7, "smoke": a["smoke"]["score"],
                         "acc": acceptance(a), "self_repeat_identical": all(r == a["g2_tokens"][:len(r)] for r in a["repeats"])})
            continue
        cmp_ = compare_arms(arms[ref], a, mode)
        g = cmp_["g2"]
        # ref / cand / mode let ae.qgate match a learned measured_best config to this G2 verdict
        rows.append({"step": step, "ref": ref, "cand": cand, "mode": mode, "pass": cmp_["pass"], "checks": cmp_["checks"], "identical": f"{g['identical_prompts']}/{g['prompts']}",
                     "top1": round(g["top1"], 4), "kl_mean": g["kl_mean"], "max_dlogprob": g["max_dlogprob"],
                     "mean_prefix": g["mean_prefix"],
                     "divergences": [(d["prompt"], d["pos"], round(d["ref_gap"], 4), d["cand_rank_in_ref"]) for d in g["divergences"]],
                     "acc": (cmp_["acc_ref"], cmp_["acc_cand"]), "smoke": (cmp_["smoke_ref"], cmp_["smoke_cand"])})
    needles = {n: a.get("needle") for n, a in arms.items() if a.get("needle")}
    hosts = {n: (a.get("host_before"), a.get("host_after")) for n, a in arms.items()}
    rep = {"rows": rows, "needles": needles, "hosts": hosts}
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=str)
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "compare", "report"])
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--arms", default="job1")
    ap.add_argument("--out", default=os.path.join(ROOT, "state", "demoq"))
    ap.add_argument("--mode", default="iq4nl", choices=["identity", "iq4nl", "ncm34"])
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        r = compare_arms(json.load(open(a.paths[0])), json.load(open(a.paths[1])), a.mode)
        print(json.dumps(r, indent=1, default=str))
        return 0 if r["pass"] else 1
    out = a.paths[0] if a.cmd == "report" and a.paths else a.out
    os.makedirs(out, exist_ok=True)
    if a.cmd == "run":
        names = JOBS.get(a.arms) or a.arms.split(",")
        if host_state()["memavail_gb"] < 30:
            print("MemAvailable < 30 GB, refusing", flush=True)
            return 2
        for n in names:
            if ARMS[n]["base"] == "fn" and host_state()["memavail_gb"] < 40:
                print(n, "skipped: MemAvailable < 40 GB", flush=True)
                continue
            run_arm(n, out)
    print(json.dumps(report(out), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
