#!/usr/bin/env python3
"""Flash-Next sparse-FA ship job, long arm (lead 01:49Z): one 64K natural-text long_probe (ae-speed v1.1 `long`) per arm,
A = measured_best (its image), B = master image + GGML_SYCL_SPARSE_FA=1 + GGML_SYCL_SPARSE_FA_MAX_ROWS=4, each after
the C1 drop + prewarm, ctx raised to 69632 for the probe. Results: state/iterations/fnsparse-058/{A,B}.json.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ae import bench, runner                                 # noqa: E402
from ae.iterate import run_pre                               # noqa: E402
from ae.rules import Rules                                   # noqa: E402

FN_KEY = "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-061599"
OUT = os.path.join(ROOT, "state", "iterations", "fnsparse-058")
CACHECTL = os.path.expanduser("~/noevia-work/agents/b50-opus-s0-files/cachectl")
GG = "/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PRE = (f"{CACHECTL} drop --gguf {GG} >/dev/null && timeout 600 {CACHECTL} prewarm --gguf {GG} "
       f"--rank {ROOT}/state/hotx/flashnext-0300-hot.tsv --n-cpu-moe 42 >/dev/null")
ARMS = {"A": ({}, None), "B": ({"GGML_SYCL_SPARSE_FA": "1", "GGML_SYCL_SPARSE_FA_MAX_ROWS": "4"}, "ae-llama-master")}


def main() -> int:
    rules = Rules.load(os.path.join(ROOT, "rules.json"))
    os.makedirs(OUT, exist_ok=True)
    for tag, (env, img) in ARMS.items():
        path = os.path.join(OUT, tag + ".json")
        if os.path.exists(path):
            continue
        cfg = json.loads(json.dumps(rules.measured_best[FN_KEY]["config"]))
        cfg["env"] = {**cfg.get("env", {}), **env}
        cfg["ctx"] = 69632
        if img:
            cfg["image"] = img
        pre = run_pre(PRE)
        cdir = os.path.join(OUT, tag)
        os.makedirs(cdir, exist_ok=True)
        res = runner.run_server_candidate(cfg, dict(rules.images), cdir, tiered=True,
                                          post=lambda c, r: r.update(long=bench.long_probe(c.base, targets=(65536,))))
        res["pre_state"] = pre
        with open(path, "w") as f:
            json.dump(res, f, indent=1, default=str)
        lg = (res.get("long") or {}).get("64k") or {}
        print(tag, "tg_4k", res.get("tg_4k"), "64K story tg", (lg.get("story") or {}).get("tg"), "pp", lg.get("pp"),
              "needle", (lg.get("needle") or {}).get("correct"), "error", res.get("error"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
