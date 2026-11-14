#!/usr/bin/env python3
"""Council r4 item 2 + the bf16nc ship check in ONE evalq job (replaces 0904): Flash-Next bit-identical across launches.

  python3 tools/detjob.py run    [--out state/iterations/det-055]     # evalq job (C1 drop + prewarm before every launch)
  python3 tools/detjob.py report [--out ...]                          # verdict table from the saved runs

One image (bf16det = master + bf16nc + GGML_SYCL_DNN_DETERMINISTIC wiring + the [FA-KERNEL] log), Flash-Next
measured_best config, arms interleaved 0 a b c 0 a b c:
  0  GGML_SYCL_BF16_NCOLS=0 (today's default)       a  BF16_NCOLS=1 (bf16nc)
  b  a + GGML_SYCL_ENABLE_DNN=0                      c  a + GGML_SYCL_DNN_DETERMINISTIC=1
  b2 b + GGML_SYCL_FA_ONEDNN=0, run twice at the end only if b's prefill attention took oneDNN SDPA (ENABLE_DNN=0 does
     not switch that off)
Per launch: the ae-speed v1 yardstick (decode, @4K, prefill 3.66K, its 24-prompt chat G2 with top-8 logprobs, smoke),
then a 16K-token prefill probe and an identity G2 (24 prompts x 64 tokens, /completion, top-10 logprobs).
Identity = the two launches of an arm give bitwise-equal tokens and top-10 logprobs on all 24 prompts.
Ship rules (lead 20:14Z / 18:55Z):
  det (b, b2 or c): 24/24 identical across launches; decode (short and @4K) within -1 % of a in both rounds; prefill
    (3.66K and 16K) within -3 % of a in both rounds; smoke >= 8.
  bf16nc (a vs 0): @4K >= +2 % in both rounds; G2 inside the quality gate (rules quality_gate) in both rounds.
Runs flagged noisy or cache-unstable void their round. Synthetic/QA data only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from ae import bench                                         # noqa: E402
from ae import c1 as c1mod                                   # noqa: E402
from ae.quality import steps_from_completion                 # noqa: E402
from ae.rules import Rules                                   # noqa: E402

FN_KEY = "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-061599"
IMAGE = "ae-llama-bf16det"
CACHECTL = os.path.expanduser("~/noevia-work/agents/b50-opus-s0-files/cachectl")
FN_GGUF = "/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PRE = (f"{CACHECTL} drop --gguf {FN_GGUF} >/dev/null && timeout 600 {CACHECTL} prewarm --gguf {FN_GGUF} "
       f"--rank {ROOT}/state/hotx/flashnext-0300-hot.tsv --n-cpu-moe 42 >/dev/null")
ARMS = {"0": {"GGML_SYCL_BF16_NCOLS": "0"},
        "a": {"GGML_SYCL_BF16_NCOLS": "1"},
        "b": {"GGML_SYCL_BF16_NCOLS": "1", "GGML_SYCL_ENABLE_DNN": "0"},
        "c": {"GGML_SYCL_BF16_NCOLS": "1", "GGML_SYCL_DNN_DETERMINISTIC": "1"},
        "b2": {"GGML_SYCL_BF16_NCOLS": "1", "GGML_SYCL_ENABLE_DNN": "0", "GGML_SYCL_FA_ONEDNN": "0"}}
ORDER = ["0", "a", "b", "c", "0", "a", "b", "c"]
N_ID, N_ID_TOK, N_ID_PROBS = 24, 64, 10
PP16K_WORDS = 13500                       # ~16K tokens (3100 words = ~3.66K tokens in the yardstick)


def fa_kernels(log_text: str) -> list[str]:
    return sorted({l.split("first use: ", 1)[1].split(" (")[0] for l in log_text.splitlines() if "[FA-KERNEL] first use:" in l})


def prefill_onednn(fa: list[str]) -> bool:
    return any(k.startswith("ONEDNN for prefill") for k in fa)


def post_probes(c: bench.Client, res: dict) -> None:
    oc = bench.OpenAIClient(c.base)
    r = oc.chat_stream(bench.synth_text(PP16K_WORDS, 7700) + "\nIn one sentence, what is this text about?", 8)
    res["pp16k"] = r.get("pp")
    res["pp16k_tokens"] = r.get("prompt_tokens")
    steps = []
    for p in bench.g2_prompts(N_ID):
        d = c.completion(p, N_ID_TOK, n_probs=N_ID_PROBS, ignore_eos=True)
        steps.append(steps_from_completion(d))
    res["id_steps"] = steps


def run(out: str) -> int:
    from ae import runner
    from ae.iterate import run_pre
    rules = Rules.load(os.path.join(ROOT, "rules.json"))
    images = dict(rules.images)
    if IMAGE not in images:
        print(f"rules image {IMAGE} missing", flush=True)
        return 2
    base = json.loads(json.dumps(rules.measured_best[FN_KEY]["config"]))
    base["image"] = IMAGE
    os.makedirs(out, exist_ok=True)
    seen: dict[str, int] = {}
    order = list(ORDER)
    i = 0
    while i < len(order):
        arm = order[i]
        i += 1
        seen[arm] = seen.get(arm, 0) + 1
        tag = f"{arm}{seen[arm]}"
        path = os.path.join(out, tag + ".json")
        if os.path.exists(path):                              # a re-queued job resumes
            res = json.load(open(path))
        else:
            cfg = json.loads(json.dumps(base))
            cfg["env"] = {**cfg.get("env", {}), **ARMS[arm]}
            ok, why = runner.preflight(rules, float(cfg.get("planned_host_gb") or 0.0))
            if not ok:
                print(f"skip {tag}: {why}", flush=True)
                return 3
            pre = run_pre(PRE)
            runner.log(f"det {tag} env {ARMS[arm]} pre rc {pre['rc']}")
            cdir = os.path.join(out, tag)
            os.makedirs(cdir, exist_ok=True)
            res = runner.run_server_candidate(cfg, images, cdir, tiered=True, post=post_probes)
            res["arm"], res["tag"], res["pre_state"] = arm, tag, pre
            with open(os.path.join(cdir, "server.log"), errors="replace") as f:
                res["fa_kernels"] = fa_kernels(f.read())
            with open(path, "w") as f:
                json.dump(res, f, indent=1, default=str)
        print(tag, {k: res.get(k) for k in ("tg", "tg_4k", "pp", "pp16k", "error")},
              "smoke", (res.get("smoke") or {}).get("score"), "fa", res.get("fa_kernels"), flush=True)
        if tag == "b1" and prefill_onednn(res.get("fa_kernels") or []) and "b2" not in order:
            order += ["b2", "b2"]                             # oneDNN SDPA still serves prefill with ENABLE_DNN=0
    print(json.dumps(report(out), indent=1, default=str))
    return 0


# ------------------------------------------------------------------ verdict (pure, unit-tested)

def identity(r1: dict, r2: dict) -> dict:
    """Bitwise equality of the identity G2 (tokens and top-10 logprobs) and of the yardstick's chat G2 texts."""
    from demo_quality import compare_steps
    g = compare_steps(r1.get("id_steps") or [], r2.get("id_steps") or [])
    texts = r1.get("g2_texts") == r2.get("g2_texts") and bool(r1.get("g2_texts"))
    n = len(r1.get("id_steps") or [])
    return {"identical": f"{g['identical_prompts']}/{n}", "max_dlogprob": g["max_dlogprob"], "chat_g2_texts_equal": texts,
            "pass": n == N_ID and g["identical_prompts"] == n and g["max_dlogprob"] == 0.0 and texts}


def _clean(r: dict) -> bool:
    c = r.get("c1") or {}
    return not r.get("error") and not c.get("noisy") and not c.get("cache_unstable")


def _rel(x, y):
    return (x / y - 1) if x and y else None


def speed_vs(cand: list[dict], ref: list[dict]) -> list[dict]:
    """Per round (1, 2): the relative change of each metric, and whether both runs of the round are clean."""
    out = []
    for rc, rr in zip(cand, ref):
        out.append({"clean": _clean(rc) and _clean(rr),
                    **{m: _rel(rc.get(m), rr.get(m)) for m in ("tg", "tg_4k", "pp", "pp16k")}})
    return out


def det_verdict(runs: list[dict], ref: list[dict]) -> dict:
    idn = identity(runs[0], runs[1]) if len(runs) == 2 else {"pass": False, "identical": "missing"}
    sp = speed_vs(runs, ref)
    speed_ok = len(sp) == 2 and all(r["clean"] for r in sp) and all(
        r["tg"] is not None and r["tg"] >= -0.01 and r["tg_4k"] is not None and r["tg_4k"] >= -0.01 and
        r["pp"] is not None and r["pp"] >= -0.03 and r["pp16k"] is not None and r["pp16k"] >= -0.03 for r in sp)
    smoke = [(r.get("smoke") or {}).get("score") for r in runs]
    smoke_ok = all(s is not None and s >= 8 for s in smoke)
    return {"identity": idn, "speed_vs_a": sp, "smoke": smoke, "pass": idn["pass"] and speed_ok and smoke_ok,
            "speed_ok": speed_ok, "smoke_ok": smoke_ok, "fa": [r.get("fa_kernels") for r in runs]}


def bf16nc_verdict(a: list[dict], z: list[dict], thr: dict) -> dict:
    from ae.quality import gate
    sp = speed_vs(a, z)
    q = [gate(ra, rz, thr, is_reference=False) for ra, rz in zip(a, z)]
    gain_ok = len(sp) == 2 and all(r["clean"] and r["tg_4k"] is not None and r["tg_4k"] >= 0.02 for r in sp)
    q_ok = len(q) == 2 and all(x.get("pass") for x in q)
    return {"speed_vs_0": sp, "quality": [{k: x.get(k) for k in ("pass", "checks", "reasons")} for x in q],
            "pass": gain_ok and q_ok, "gain_ok": gain_ok, "quality_ok": q_ok}


def report(out: str) -> dict:
    runs: dict[str, list[dict]] = {}
    for arm in ARMS:
        for n in (1, 2):
            p = os.path.join(out, f"{arm}{n}.json")
            if os.path.exists(p):
                runs.setdefault(arm, []).append(json.load(open(p)))
    rules = Rules.load(os.path.join(ROOT, "rules.json"))
    rep: dict = {"at": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), "runs": {}}
    for arm, rs in runs.items():
        rep["runs"][arm] = [{"tg": r.get("tg"), "tg_4k": r.get("tg_4k"), "pp": r.get("pp"), "pp16k": r.get("pp16k"),
                             "smoke": (r.get("smoke") or {}).get("score"), "error": r.get("error"),
                             "c1": c1mod.summary_line(r.get("c1")), "fa": r.get("fa_kernels")} for r in rs]
    for arm in ("0", "a"):
        if len(runs.get(arm, [])) == 2:
            rep[f"identity_{arm}"] = identity(*runs[arm])
    for arm in ("b", "c", "b2"):
        if arm in runs and len(runs.get("a", [])) == 2:
            rep[f"det_{arm}"] = det_verdict(runs[arm], runs["a"])
    if len(runs.get("a", [])) == 2 and len(runs.get("0", [])) == 2:
        rep["bf16nc"] = bf16nc_verdict(runs["a"], runs["0"], rules.fact("quality_gate"))
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=str)
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--out", default=os.path.join(ROOT, "state", "iterations", "det-055"))
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run(a.out)
    print(json.dumps(report(a.out), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
