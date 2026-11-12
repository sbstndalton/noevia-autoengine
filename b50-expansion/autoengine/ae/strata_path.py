"""The unit's Strata SYCL path (engine/strata, MIT): q36-family MoE fully resident on two cards, MTP drafts.

A candidate config with engine "strata-q36" becomes (1) a Strata server run config (serve/server.py, OpenAI +
streaming + tools + logprobs) whose `exe` is engine/launch/strata-engine.sh, and (2) the engine flags that
launcher forces, so the measured flags are exactly the sealed ones whatever the server's own drafting logic adds.
"""
from __future__ import annotations

import json
import os
import subprocess

from .model import ModelProfile, GiB

AE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(AE, "engine")
STRATA_PY = os.path.expanduser("~/noevia-work/strata/venv/bin/python")   # read-only use of the existing venv
MODELS_ROOT = "/srv/noevia-models"

# calibration: strata-q36/runs/par2-k24-mtp3.log (split 24, 8K ctx): GPU0 3.55 GiB / GPU1 4.03 GiB in use before the
# routed experts (dense Q8_0 copies, embeddings on both cards, head + MTP block on the last, buffers, KV)
CAL = {"split": 24, "ctx": 8192, "dev0_base_gib": 3.55, "dev1_base_gib": 4.03, "dense_layer_gib": 0.1225}


def supports(m: ModelProfile, rules_engine: dict) -> bool:
    g = rules_engine.get("geometry", {})
    return m.arch == g.get("arch") and m.n_layers == g.get("n_layers") and m.n_expert == g.get("n_expert")


def kv_fp32_per_token(m: ModelProfile, layers) -> int:
    return int(sum(m.kv_elems_per_layer[i][0] * 4 for i in layers if i in m.kv_elems_per_layer))


def fit(m: ModelProfile, split: int, ctx: int, usable_gib: float, margin_gib: float) -> dict:
    """Per-card GiB for a layer split at `split` (blocks [0, split) on GPU0), every expert resident."""
    e = m.expert_bytes_per_layer
    d = split - CAL["split"]
    dev0 = (CAL["dev0_base_gib"] + d * CAL["dense_layer_gib"] + sum(e.get(i, 0) for i in range(split)) / GiB
            + kv_fp32_per_token(m, range(split)) * (ctx - CAL["ctx"]) / GiB)
    mtp_exp = m.bytes_by_class.get("mtp", 0) * 0.55 / GiB            # the MTP block's experts live on the last card
    dev1 = (CAL["dev1_base_gib"] - d * CAL["dense_layer_gib"] + sum(e.get(i, 0) for i in range(split, m.n_layers)) / GiB
            + mtp_exp + kv_fp32_per_token(m, range(split, m.n_layers)) * (ctx - CAL["ctx"]) / GiB)
    lim = usable_gib - margin_gib
    return {"gpu_gib": [round(dev0, 2), round(dev1, 2)], "ok": dev0 <= lim and dev1 <= lim, "limit_gib": round(lim, 2)}


def choose_split(m: ModelProfile, ctx: int, usable_gib: float, margin_gib: float) -> int | None:
    """Largest GPU0 share that fits (GPU0 is the fast-PCIe card; both hold their experts)."""
    for k in range(m.n_layers - 1, 0, -1):
        if fit(m, k, ctx, usable_gib, margin_gib)["ok"]:
            return k
    return None


def engine_flags(cfg: dict) -> list[str]:
    a = ["--model", os.path.join(MODELS_ROOT, cfg["gguf"]), "--layer-split", str(cfg["layer_split"]),
         "--max-context", str(cfg["ctx"])]
    sp = cfg.get("spec")
    a += ["--mtp", str(sp.get("n_max", 3) if sp else 0)]
    return a


def tokenizer_pack(gguf_rel: str, out_dir: str) -> str:
    """The pack's tokenizer/ from the GGUF vocabulary (CPU only, seconds)."""
    tk = os.path.join(out_dir, "tokenizer")
    if not os.path.exists(os.path.join(tk, "vocab.json")):
        os.makedirs(out_dir, exist_ok=True)
        subprocess.run([STRATA_PY, os.path.join(ENGINE, "strata", "tools", "strata_tokenizer.py"), "--gguf",
                        os.path.join(MODELS_ROOT, gguf_rel), "--out", out_dir], check=True, timeout=600)
    return tk


def server_config(cfg: dict, tokenizer: str, log_path: str, container: str, model_name: str,
                  exe: str | None = None) -> dict:
    return {"backend": "sycl", "exe": exe or os.path.join(ENGINE, "launch", "strata-engine.sh"),
            "cwd": os.path.join(ENGINE, "strata"), "tokenizer": tokenizer, "model_name": model_name,
            "arch": "qwen35moe", "log": log_path, "host": "127.0.0.1", "drafting": "off",
            "layer_split": str(cfg["layer_split"]),
            "env": {"AE_STRATA_ARGS": " ".join(engine_flags(cfg)), "AE_STRATA_NAME": container,
                    "AE_STRATA_BIN": cfg.get("binary", "build-sycl-aot/strata-q36"),
                    "AE_STRATA_IMAGE": cfg.get("runtime_image", "dfd8e9bfdc67"),
                    "AE_STRATA_MODELS": os.path.dirname(os.path.join(MODELS_ROOT, cfg["gguf"]))},
            "args": engine_flags(cfg)}


def server_argv(config_path: str, port: int) -> list[str]:
    return [STRATA_PY, os.path.join(ENGINE, "strata", "serve", "server.py"), "--engine", "strata", "--config",
            config_path, "--host", "127.0.0.1", "--port", str(port), "--offline"]


def write_config(path: str, conf: dict) -> str:
    with open(path, "w") as f:
        json.dump(conf, f, indent=1)
    return path
