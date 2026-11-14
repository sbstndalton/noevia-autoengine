"""Council r2 item 2 (r2-hygiene), GPU checks (b) + (c): the 27B -> Flash-Next switch sequence, AE_LOAD_HYGIENE 0 vs 1.

    python3 state/hygiene/seq.py SPEC.json        (inside ONE evalq job)
    python3 state/hygiene/seq.py --report SPEC.json

Per round, per arm (hyg0, hyg1; ABAB):
  1. cachectl drop of the whole 27B file (its load is cold), C1 drop + prewarm of Flash-Next (hysweep.pre_run).
  2. 27B (rules measured_best config, ctx 32768) with AE_LOAD_HYGIENE=arm: load_s = cold load, then greedy 3 x 512
     (/completion, temperature 0, ignore_eos, token ids) for (c).
  3. After the 27B exits: `cachectl residency` of Flash-Next (this branch's binary: cpu_repacked split out) for (b).
  4. Flash-Next (frozen config, AE_LOAD_HYGIENE=1) WITHOUT a new prewarm: the speed measurement (@4K) for (b).
Results: state/hygiene/<name>/<arm>.r<n>.{27b,fn}.json (a re-queued job resumes).
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hysweep  # noqa: E402
from hysweep import WT, FN  # noqa: E402

from ae import bench, runner  # noqa: E402

CACHECTL_NEW = "/srv/noevia-models/cargo-targets/autoengine-r2-hygiene/release/cachectl"
M27 = "/srv/noevia-models/candidates/hf-downloads/qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf"
N_TOK, N_PROMPTS = 512, 3


def sh(argv: list[str], tmo: float) -> dict:
    t0 = time.time()
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=tmo)
        out = r.stdout.strip()
        try:
            j = json.loads(out.splitlines()[-1]) if out else None
        except ValueError:
            j = None
        return {"rc": r.returncode, "s": round(time.time() - t0, 1), "json": j, "tail": (r.stdout + r.stderr)[-300:]}
    except subprocess.TimeoutExpired:
        return {"rc": None, "s": tmo, "json": None, "tail": "timeout"}


def cfg_27b(hyg: int) -> dict:
    with open(os.path.join(WT, "rules.json")) as f:
        mb = json.load(f)["measured_best"]
    cfg = copy.deepcopy(next(v["config"] for k, v in mb.items() if k.startswith("Qwen3.8-27B")))
    cfg["image"] = "ae-llama-hygiene"
    cfg["ctx"] = 32768
    cfg["env"] = dict(cfg.get("env") or {}, AE_LOAD_HYGIENE=str(hyg))
    return cfg


def measure_greedy(base_url: str, log=print, tiered: bool = False, slow: bool = False, quick: bool = False) -> dict:
    c = bench.OpenAIClient(base_url, timeout=900)
    res: dict = {"t_start": time.time(), "kind": "greedy", "loadavg_start": list(os.getloadavg()), "greedy": []}
    for i, p in enumerate(bench.g2_prompts(N_PROMPTS)):
        body = {"prompt": p, "n_predict": N_TOK, "temperature": 0.0, "top_k": 1, "seed": 42, "cache_prompt": False,
                "stream": False, "n_probs": 1, "post_sampling_probs": False, "ignore_eos": True}
        r = c._req("/completion", body, timeout=900)
        t = r.get("timings") or {}
        res["greedy"].append({"i": i, "content": r.get("content"), "ids": [x.get("id") for x in r.get("completion_probabilities") or []],
                              "tg": t.get("predicted_per_second")})
        log(f"greedy {i}: {len(res['greedy'][-1]['ids'])} tokens, {t.get('predicted_per_second')} t/s")
    res["t_end"] = time.time()
    return res


def run(spec_path: str) -> None:
    with open(spec_path) as f:
        spec = json.load(f)
    out_dir = os.path.join(WT, "state", "hygiene", spec["name"])
    os.makedirs(out_dir, exist_ok=True)
    fn_base, images = hysweep.base_config()
    images.update(spec["images"])
    orig = bench.measure_openai
    for rnd in range(1, int(spec.get("rounds", 2)) + 1):
        for hyg in spec.get("order", [0, 1]):
            tag = f"hyg{hyg}.r{rnd}"
            if os.path.exists(os.path.join(out_dir, tag + ".fn.json")):
                continue
            ok, why = runner.preflight(runner.Rules.load(os.path.join(WT, "rules.json")), 0.0)
            if not ok:
                runner.log(f"seq {tag}: preflight failed: {why}; stopping")
                return
            t_wait = time.time()
            while os.getloadavg()[0] > 6 and time.time() - t_wait < 900:
                runner.log(f"seq {tag}: load {os.getloadavg()[0]:.1f} > 6, waiting")
                time.sleep(30)
            cdir = os.path.join(out_dir, tag)
            os.makedirs(cdir, exist_ok=True)
            pre = {"drop27b": sh([CACHECTL_NEW, "drop", "--gguf", M27, "--n-cpu-moe", "0"], 300)}
            pre["fn"] = hysweep.pre_run(os.path.join(cdir, "pre.json"))
            pre["fn_resid_before"] = sh([CACHECTL_NEW, "residency", "--gguf", FN, "--n-cpu-moe", "42"], 120)
            runner.log(f"seq {tag}: 27B dropped rc {pre['drop27b']['rc']}, FN prewarm rc {pre['fn']['prewarm']['rc']}")
            # 2. the 27B, cold
            d27 = os.path.join(cdir, "27b")
            os.makedirs(d27, exist_ok=True)
            bench.measure_openai = measure_greedy
            try:
                r27 = runner.run_server_candidate(cfg_27b(hyg), images, d27, tiered=False)
            finally:
                bench.measure_openai = orig
            r27.update(arm=f"hyg{hyg}", round=rnd, pre_state=pre)
            # 3. Flash-Next residency after the 27B exited
            r27["fn_resid_after"] = sh([CACHECTL_NEW, "residency", "--gguf", FN, "--n-cpu-moe", "42"], 120)
            with open(os.path.join(cdir, "27b", "server.log"), errors="replace") as f:
                r27["log_lines"] = [ln[:240] for ln in f.read().splitlines()
                                    if any(k in ln for k in ("repack", "model buffer size", "load time"))][:40]
            with open(os.path.join(out_dir, tag + ".27b.json"), "w") as f:
                json.dump(r27, f, indent=1, default=str)
            cl = ((r27["fn_resid_after"].get("json") or {}).get("classes") or {}).get("cpu_experts") or {}
            runner.log(f"seq {tag}: 27B load_s {r27.get('load_s')} err {r27.get('error')}; FN cpu_experts resident {cl.get('frac')}")
            # 4. Flash-Next with hygiene on, no new prewarm
            dfn = os.path.join(cdir, "fn")
            os.makedirs(dfn, exist_ok=True)
            fcfg = hysweep.arm_config(fn_base, {"env": {"AE_LOAD_HYGIENE": 1}, "set": {"image": "ae-llama-hygiene"}})
            rfn = runner.run_server_candidate(fcfg, images, dfn, tiered=True)
            rfn.update(arm=f"hyg{hyg}", round=rnd)
            with open(os.path.join(out_dir, tag + ".fn.json"), "w") as f:
                json.dump(rfn, f, indent=1, default=str)
            runner.log(f"seq {tag}: FN (no prewarm) tg {rfn.get('tg')} @4K {rfn.get('tg_4k')} err {rfn.get('error')}")
    print(report(spec_path))


def _load(p: str) -> dict | None:
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def report(spec_path: str) -> str:
    with open(spec_path) as f:
        spec = json.load(f)
    out_dir = os.path.join(WT, "state", "hygiene", spec["name"])
    L = [f"# r2-hygiene seq {spec['name']}: 27B (hyg arm) -> Flash-Next (hyg 1, no prewarm)", ""]
    ref = None
    for rnd in range(1, int(spec.get("rounds", 2)) + 1):
        for hyg in spec.get("order", [0, 1]):
            tag = f"hyg{hyg}.r{rnd}"
            a, b = _load(os.path.join(out_dir, tag + ".27b.json")), _load(os.path.join(out_dir, tag + ".fn.json"))
            if not a:
                continue
            cl = ((a.get("fn_resid_after") or {}).get("json") or {}).get("classes") or {}
            c0 = ((((a.get("pre_state") or {}).get("fn_resid_before") or {}).get("json") or {}).get("classes") or {})
            g = a.get("greedy") or []
            if ref is None and g:
                ref = g
            same = [x.get("content") == y.get("content") and x.get("ids") == y.get("ids") for x, y in zip(ref or [], g)]
            ld = (a.get("loadavg_start") or [None])[0]
            L.append(f"- {tag}: 27B load_s {a.get('load_s')} err {a.get('error')} greedy identical to first run "
                     f"{sum(same)}/{len(same)} tg {[x.get('tg') for x in g]} | FN cpu_experts resident "
                     f"{(c0.get('cpu_experts') or {}).get('frac')} -> {(cl.get('cpu_experts') or {}).get('frac')} "
                     f"(cpu_repacked {(cl.get('cpu_repacked') or {}).get('frac')}) | FN no-prewarm "
                     f"tg {(b or {}).get('tg')} @4K {(b or {}).get('tg_4k')} majflt {((b or {}).get('c1') or {}).get('majflt_window')} "
                     f"err {(b or {}).get('error')} | load {ld}")
            L.append("    27B log: " + "; ".join(a.get("log_lines") or [])[:400])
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
