"""Council r5 item 6 (r5-gpulayers): Flash-Next, frozen (--n-cpu-moe 42) vs cell (expert_gpu_layers: the 13 smallest
expert layers of GPU0's range 0-25 follow their layer onto GPU0, one -ot for the other 29 CPU layers). Trimmed copy of
r3-mmidq2's mqsweep.py (e6cd6a67): same base config, same C1 speed measure plus one 16K prefill, same report math.
Changes: per-arm drop + prewarm of the arm's own CPU-expert layers (cachectl --cpu-expert-layers, this branch's build),
per-card VRAM peak sampled through the whole launch (xe fdinfo every 5 s), a "fit" measure (one ~128K prompt at -c
135168) for the follow-up fit job.

    python3 state/gpulayers/glsweep.py SPEC.json        (inside ONE evalq job)
    python3 state/gpulayers/glsweep.py --report SPEC.json

SPEC: {"name", "rounds", "baseline", "images", "ctx", "arms": [{"id", "measure": speed16|fit, "env", "set", "rounds"}]}
Arms run in spec order, round by round (A B A B), so each arm meets the baseline once per round.
Results: state/gpulayers/<name>/<arm>.r<n>.json (a re-queued job resumes).
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import threading
import time

WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, WT)

from ae import bench, runner  # noqa: E402
from ae.launch import cpu_expert_layers  # noqa: E402
from ae.quality import compare_g2  # noqa: E402

CACHECTL = os.path.expanduser("~/noevia-work/agents/r5-gpulayers-files/cachectl")
FN = ("/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/"
      "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
RANK = os.path.join(WT, "state", "hotx", "flashnext-0300-hot.tsv")
PP16_TOKENS = 16384
FIT_TOKENS = 128 * 1024
OUT_ROOT = os.path.join(WT, "state", "gpulayers")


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
    return cfg, dict(plan["engines"])


def arm_config(base: dict, arm: dict, spec: dict) -> dict:
    cfg = copy.deepcopy(base)
    if spec.get("ctx"):
        cfg["ctx"] = int(spec["ctx"])
    cfg["env"].update({k: str(v) for k, v in (spec.get("env") or {}).items()})
    cfg["env"].update({k: str(v) for k, v in (arm.get("env") or {}).items()})
    for k, v in (arm.get("set") or {}).items():
        cfg[k] = v
    return cfg


def pre_run(cfg: dict, out: str) -> dict:
    """C1 rule 7: drop every class of the model's file pages, then prewarm THIS arm's CPU-expert layers in rank order."""
    cpu = ",".join(str(i) for i in cpu_expert_layers(cfg))
    rec = {"cpu_expert_layers": cpu}
    for key, cmd, tmo in (("drop", [CACHECTL, "drop", "--gguf", FN], 300),
                          ("prewarm", [CACHECTL, "prewarm", "--gguf", FN, "--rank", RANK, "--cpu-expert-layers", cpu], 600),
                          ("residency", [CACHECTL, "residency", "--gguf", FN, "--cpu-expert-layers", cpu], 120)):
        t0 = time.time()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=tmo)
            rec[key] = {"rc": r.returncode, "s": round(time.time() - t0, 1), "tail": (r.stdout + r.stderr)[-600:]}
        except subprocess.TimeoutExpired:
            rec[key] = {"rc": None, "s": tmo, "tail": "timeout"}
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
    return rec


class VramPeak:
    """max per-card resident VRAM of the server container (xe fdinfo) every 5 s while the launch runs"""

    def __enter__(self):
        self.peak: dict = {}
        self._stop = threading.Event()

        def loop():
            while not self._stop.wait(5):
                for k, v in (runner.vram_fdinfo_gib(runner.SERVER) or {}).items():
                    self.peak[k] = max(self.peak.get(k, 0.0), v)
        self._th = threading.Thread(target=loop, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._th.join(30)


def _token_pool(c, n_tokens: int, seed: int) -> list[int]:
    words = max(64, int(n_tokens * 0.9))
    while True:
        ids = c._req("/tokenize", {"content": bench.synth_text(words, seed), "add_special": False}, timeout=900)["tokens"]
        if len(ids) >= n_tokens:
            return ids[:n_tokens]
        words = int(words * 1.3) + 16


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
    res.update(pp16=t.get("prompt_per_second"), pp16_n=t.get("prompt_n"), pp16_wall_s=round(time.time() - t0, 1))
    log(f"pp16: {t.get('prompt_n')} tok at {t.get('prompt_per_second')} t/s")
    res["t_end"] = time.time()
    return res


def measure_fit(base_url: str, log=print, tiered: bool = False, slow: bool = False, quick: bool = False) -> dict:
    """fit128k shape: one ~128K-token prompt + 160 greedy tokens (ignore_eos)"""
    c = bench.OpenAIClient(base_url, timeout=3600)
    res: dict = {"t_start": time.time(), "kind": "fit"}
    ids = _token_pool(c, FIT_TOKENS - 600, 11)
    t0 = time.time()
    r = c._req("/completion", {"prompt": ids, "n_predict": 160, "temperature": 0.0, "top_k": 1, "seed": 42,
                               "ignore_eos": True, "cache_prompt": False, "stream": False}, timeout=3600)
    t = r.get("timings") or {}
    res.update(fit_wall_s=round(time.time() - t0, 1), fit_prompt_n=t.get("prompt_n"), pp=t.get("prompt_per_second"),
               tg=t.get("predicted_per_second"), fit_tg_n=t.get("predicted_n"), draft_n=t.get("draft_n"),
               draft_n_accepted=t.get("draft_n_accepted"), fit_text_head=(r.get("content") or "")[:160])
    log(f"fit: {t.get('prompt_n')} tok pp {t.get('prompt_per_second')} tg {t.get('predicted_per_second')}")
    res["t_end"] = time.time()
    return res


_ORIG_MEASURE = bench.measure_openai
MEASURES = {"speed16": measure_speed16, "fit": measure_fit}


def run(spec_path: str) -> None:
    with open(spec_path) as f:
        spec = json.load(f)
    out_dir = os.path.join(OUT_ROOT, spec["name"])
    os.makedirs(out_dir, exist_ok=True)
    base, images = base_config()
    images.update(spec.get("images") or {})
    orig = bench.measure_openai
    for rnd in range(1, int(spec.get("rounds", 2)) + 1):
        for arm in spec["arms"]:
            if rnd not in arm.get("rounds", list(range(1, 99))):
                continue
            tag = f"{arm['id']}.r{rnd}"
            out = os.path.join(out_dir, tag + ".json")
            if os.path.exists(out):
                continue
            cfg = arm_config(base, arm, spec)
            cdir = os.path.join(out_dir, tag)
            os.makedirs(cdir, exist_ok=True)
            ok, why = runner.preflight(runner.Rules.load(os.path.join(WT, "rules.json")), 0.0)
            if not ok:
                runner.log(f"glsweep {tag}: preflight failed: {why}; stopping")
                return
            t_wait = time.time()
            while os.getloadavg()[0] > 6 and time.time() - t_wait < 900:
                runner.log(f"glsweep {tag}: load {os.getloadavg()[0]:.1f} > 6, waiting")
                time.sleep(30)
            pre = pre_run(cfg, os.path.join(cdir, "pre.json"))
            runner.log(f"glsweep {spec['name']} {tag}: drop rc {pre['drop']['rc']} prewarm rc {pre['prewarm']['rc']} "
                       f"{pre['prewarm']['s']} s; env {arm.get('env')} set {arm.get('set')}")
            bench.measure_openai = MEASURES[arm.get("measure", "speed16")]
            try:
                with VramPeak() as vp:
                    res = runner.run_server_candidate(cfg, images, cdir, tiered=True)
            finally:
                bench.measure_openai = orig
            res.update(arm=arm["id"], round=rnd, cfg=cfg, pre_state=pre, vram_peak_gib=vp.peak,
                       vram_headroom_gib={k: round(16.0 - v, 2) for k, v in vp.peak.items()})
            with open(os.path.join(cdir, "server.log"), errors="replace") as f:
                slog = f.read()
            res["log_counts"] = {k: slog.count(k) for k in ("GGML_SYCL_MMID_Q2_0: 1", "failed to allocate",
                                                            "=CPU", "--n-cpu-moe")}
            res["log_lines"] = [ln[:240] for ln in slog.splitlines()
                                if any(k in ln for k in ("compute buffer size", "failed to allocate", "GGML_SYCL_MMID",
                                                         "model buffer size", "graph splits"))][:80]
            with open(out, "w") as f:
                json.dump(res, f, indent=1, default=str)
            runner.log(f"glsweep {tag}: error {res.get('error')} tg {res.get('tg')} @4K {res.get('tg_4k')} pp {res.get('pp')} "
                       f"pp16 {res.get('pp16')} acc {res.get('draft_acceptance')} smoke {(res.get('smoke') or {}).get('score')} "
                       f"vram peak {vp.peak}")
    print(report(spec_path))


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
    out_dir = os.path.join(OUT_ROOT, spec["name"])
    R = int(spec.get("rounds", 2))
    base_id = spec.get("baseline", spec["arms"][0]["id"])
    L = [f"# glsweep {spec['name']} (baseline {base_id})", ""]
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
                q = f" | G2 vs base: top1 {g['top1']:.3f} kl {g['kl_mean']:.4f}"
            c1 = x.get("c1") or {}
            L.append((f"  NOISY (noise_cores {c1.get('noise_cores')}) " if c1.get("noisy") else "")
                     + f"- {a['id']} r{r}: err {str(x.get('error'))[:80] if x.get('error') else 'none'}; tg {_f(x.get('tg'))} "
                     f"@4K {_f(x.get('tg_4k'))} pp {_f(x.get('pp'), 1)} pp16 {_f(x.get('pp16'), 1)} "
                     f"acc {_f(x.get('draft_acceptance'), 3)} smoke {(x.get('smoke') or {}).get('score')} "
                     f"load_s {x.get('load_s')} noise_cores {c1.get('noise_cores')} cache_unstable {c1.get('cache_unstable')} "
                     f"swap {x.get('swap_in_mb')} ram_peak {x.get('ram_peak_gb')} vram peak {x.get('vram_peak_gib')} "
                     f"headroom {x.get('vram_headroom_gib')} logs {x.get('log_counts')}{q}")
            if x.get("fit_prompt_n"):
                L.append(f"    fit: {x['fit_prompt_n']} tok pp {_f(x.get('pp'), 1)} tg {_f(x.get('tg'))} "
                         f"acc {x.get('draft_n_accepted')}/{x.get('draft_n')}")
    for a in spec["arms"]:
        vs = a.get("vs", base_id)
        if a["id"] in (vs, base_id):
            continue
        for metric in ("tg_4k", "tg", "pp", "pp16", "draft_acceptance"):
            pairs = []
            for r in range(1, R + 1):
                x, b = runs.get((a["id"], r)), runs.get((vs, r))
                if x and b and isinstance(x.get(metric), (int, float)) and isinstance(b.get(metric), (int, float)) and b[metric]:
                    pairs.append(x[metric] / b[metric] - 1 if metric != "draft_acceptance" else x[metric] - b[metric])
            if pairs:
                L.append(f"  {a['id']} {metric} vs base per round: " + ", ".join(
                    f"{p * 100:+.1f}%" if metric != "draft_acceptance" else f"{p:+.3f}" for p in pairs))
    txt = "\n".join(L)
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(txt + "\n")
    return txt


if __name__ == "__main__":
    if sys.argv[1] == "--report":
        print(report(sys.argv[2]))
    else:
        run(sys.argv[1])
