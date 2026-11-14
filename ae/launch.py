"""Config -> exact docker/llama.cpp command. Used by the measuring job AND by the router entry
(bin/ae-launch), so what was measured is byte-for-byte what the router runs.

    bin/ae-launch CONFIG.json --port 18190 --name nrouter-llama [--alias NAME]   (execs docker run, foreground)
"""
from __future__ import annotations

import argparse
import grp
import json
import os
import sys

MODELS_ROOT = "/srv/noevia-models"
RENDER_BY_INDEX = {0: "renderD128", 1: "renderD129"}     # level_zero order == PCI order (probe.py)


def render_gid() -> str:
    try:
        return str(grp.getgrnam("render").gr_gid)
    except KeyError:
        return "render"


# llama.cpp's own --n-cpu-moe pattern (common.h LLM_FFN_EXPS_REGEX), so -ot matches exactly the same tensors per layer
FFN_EXPS_REGEX = r"\.ffn_(up|down|gate|gate_up)_(ch|)exps"


def cpu_expert_layers(cfg: dict) -> list[int]:
    """Layers whose routed experts stay in host memory: 0..n_cpu_moe-1 minus expert_gpu_layers (council r5 item 6)."""
    gpu = set(cfg.get("expert_gpu_layers") or ())
    return [i for i in range(int(cfg.get("n_cpu_moe") or 0)) if i not in gpu]


def cpu_moe_args(cfg: dict) -> list[str]:
    """--n-cpu-moe N, or with expert_gpu_layers one -ot that keeps only the remaining layers' experts on the CPU
    (the other expert layers then follow their layer onto its card, no -ts change)."""
    if not cfg.get("n_cpu_moe"):
        return []
    if not cfg.get("expert_gpu_layers"):
        return ["--n-cpu-moe", str(cfg["n_cpu_moe"])]
    keep = cpu_expert_layers(cfg)
    return ["-ot", "blk\\.(" + "|".join(str(i) for i in keep) + ")" + FFN_EXPS_REGEX + "=CPU"] if keep else []


def model_args(cfg: dict) -> list[str]:
    """Placement/numerics flags shared by llama-server and llama perplexity."""
    a = ["-m", "/m/" + cfg["gguf"], "-ngl", "99", "-ub", str(cfg["ubatch"]), "-b", str(cfg["batch"]),
         "-fa", "on" if cfg.get("fa", True) else "off"]
    if len(cfg["devices"]) > 1:
        a += ["-sm", cfg["split_mode"]]
        if cfg.get("tensor_split"):
            a += ["-ts", ",".join(str(x) for x in cfg["tensor_split"])]
    a += cpu_moe_args(cfg)
    for ot in cfg.get("override_tensor") or []:
        a += ["-ot", ot]
    kv = cfg.get("kv_type", "f16")
    a += ["-ctk", kv, "-ctv", kv]
    if not cfg.get("kv_offload", True):
        a += ["--no-kv-offload"]
    if cfg.get("threads"):
        a += ["-t", str(cfg["threads"])]
    if cfg.get("no_warmup"):
        a += ["--no-warmup"]
    return a


def server_args(cfg: dict, alias: str | None = None) -> list[str]:
    a = model_args(cfg) + ["-c", str(cfg["ctx"]), "-np", "1", "--jinja", "--metrics", "--no-webui",
                           "--host", "0.0.0.0", "--port", "8080"]
    sp = cfg.get("spec")
    if sp:
        a += ["--spec-type", sp["type"]]
        if sp.get("model"):
            a += ["--model-draft", "/m/" + sp["model"], "--spec-draft-ngl", "99"]
        if sp["type"].startswith("draft-"):
            a += ["--spec-draft-n-max", str(sp.get("n_max", 3))]
        if sp["type"] == "ngram-simple" and sp.get("size_m"):
            a += ["--spec-ngram-simple-size-m", str(sp["size_m"])]
    a += [str(x) for x in cfg.get("extra_args") or []]      # engine-specific flags (e.g. the SSD tier's)
    if alias:
        a += ["--alias", alias]
    return a


def docker_prefix(cfg: dict, name: str, extra_mounts: list[str] | None = None, port: int | None = None,
                  detach: bool = False) -> list[str]:
    a = ["docker", "run", "--rm", "--name", name]
    if detach:
        a.insert(2, "-d")
    for k, v in sorted((cfg.get("env") or {}).items()):
        a += ["-e", f"{k}={v}"]
    a += [str(x) for x in (cfg.get("docker_args") or [])]      # extra docker run options (e.g. --ulimit memlock=-1:-1)
    for d in cfg["devices"]:
        a += ["--device", f"/dev/dri/{RENDER_BY_INDEX[d]}"]
    a += ["--group-add", render_gid()]
    if port:
        a += ["-p", f"127.0.0.1:{port}:8080"]
    a += ["-v", f"{MODELS_ROOT}:/m:ro"]
    for m in list(cfg.get("mounts") or []) + list(extra_mounts or []):
        a += ["-v", m]
    if cfg.get("mem_limit_gb"):
        a += [f"--memory={cfg['mem_limit_gb']}g", f"--memory-swap={cfg['mem_limit_gb']}g"]
    return a


def server_argv(cfg: dict, images: dict, name: str, port: int, alias: str | None = None,
                detach: bool = False) -> list[str]:
    img = images[cfg["image"]]
    return (docker_prefix(cfg, name, port=port, detach=detach) + ["--entrypoint", img.get("tool", "/app/llama-server"),
                                                                   img["ref"]] + server_args(cfg, alias))


def perplexity_argv(cfg: dict, images: dict, name: str, workdir: str, text: str, base: str, mode: str,
                    chunks: int, chunk_ctx: int = 512) -> list[str]:
    """mode 'base' writes base logits, 'kld' compares against them (paths inside /work)."""
    img = images[cfg["image"]]
    tool = img["perplexity"]
    c = dict(cfg)
    c["batch"] = max(c["ubatch"], chunk_ctx)
    a = docker_prefix(c, name, extra_mounts=[f"{workdir}:/work"]) + ["--entrypoint", tool[0], img["ref"]] + tool[1:]
    a += model_args(c) + ["-c", str(chunk_ctx), "--chunks", str(chunks), "-f", f"/work/{text}"]
    a += ["--kl-divergence-base", f"/work/{base}"] if mode == "base" else ["--kl-divergence-base", f"/work/{base}",
                                                                          "--kl-divergence"]
    return a


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--port", type=int, default=18190)
    ap.add_argument("--name", default="nrouter-llama")
    ap.add_argument("--alias")
    ap.add_argument("--print", action="store_true", help="print the command instead of exec")
    a = ap.parse_args(argv)
    with open(a.config) as f:
        doc = json.load(f)
    cfg, images = doc["config"], doc["images"]
    if cfg["engine"] != "llamacpp":
        sys.exit(f"ae-launch: engine {cfg['engine']} is not launchable here")
    argv_ = server_argv(cfg, images, a.name, a.port, a.alias or doc.get("alias"))
    if a.print:
        print(" ".join(argv_))
        return
    subprocess_free_exec(argv_)


def subprocess_free_exec(argv_):
    os.execvp(argv_[0], argv_)


if __name__ == "__main__":
    main()
