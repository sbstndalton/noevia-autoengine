#!/usr/bin/env python3
"""Install a task-scoped Qwen3.8-27B config or queue a guarded run."""
import argparse
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVAL = ROOT / "evals"
LADDER = HERE.parent / "ladder"
BASE = EVAL / "models/ladder-qwen38-27b-q4-2gpu-tensor-kvq8-g1bias.conf"


def publish(path, content):
    if path.exists():
        raise FileExistsError(path)
    stage = path.with_name(f".{path.name}.kvhost-next")
    with stage.open("x") as file:
        file.write(content)
    stage.rename(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--image")
    p.add_argument("--host", type=int, choices=range(1, 17))
    p.add_argument("--ub", type=int, choices=(128, 256, 512, 1024), default=512)
    p.add_argument("--threads", type=int, choices=(8, 12, 16, 24), default=8)
    p.add_argument("--split", choices=("8150:14255", "8650:13755", "9100:13305", "9728:9728"))
    p.add_argument("--env", action="append", default=[])
    p.add_argument("--job")
    p.add_argument("--ctx", type=int, choices=(32768, 57344, 131072, 241664, 262144), default=57344)
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--smoke-job")
    p.add_argument("--draft-q8", action="store_true")
    p.add_argument("--est", type=int, default=10)
    p.add_argument("--timeout", type=int, default=2400)
    a = p.parse_args()
    if not re.fullmatch(r"[a-z0-9-]+", a.name):
        p.error("invalid config name")
    name = "ladder-kvhost-" + a.name
    path = EVAL / f"models/{name}.conf"
    if a.image:
        if not re.fullmatch(r"(master|kvhot-b|kvhost-[a-z0-9-]+)", a.image):
            p.error("invalid image suffix")
        env = list(a.env)
        if a.host is not None:
            env.append(f"LLAMA_KV_HOST_LAYERS={a.host}")
        if any(not re.fullmatch(r"[A-Z0-9_]+=[a-zA-Z0-9_-]+", s) for s in env):
            p.error("invalid environment flag")
        body = BASE.read_text().replace("5f60181-master", "5f60181-" + a.image)
        body = body.replace("-ub 512", f"-ub {a.ub}").replace("--threads 8", f"--threads {a.threads}")
        if a.ctx == 57344:
            body = body.replace("CTX=32768", "CTX=57344")
        if a.draft_q8:
            body = body.replace(" --spec-type draft-mtp", " -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp")
        if a.split:
            gpu0, gpu1 = a.split.split(":")
            body = body.replace("GPU2_TENSOR_GPU0_WEIGHT=8150", f"GPU2_TENSOR_GPU0_WEIGHT={gpu0}")
            body += f"\nGPU2_TENSOR_GPU1_WEIGHT={gpu1}\n"
        if env:
            body = body.replace('DENV="', 'DENV="' + " ".join("-e " + s for s in env) + " ", 1)
        publish(path, body)
    if a.job:
        if not re.fullmatch(r"[a-z0-9-]+", a.job) or not path.is_file():
            p.error("invalid job suffix or missing configuration")
        if a.ctx in (32768, 57344) or a.smoke_only:
            smoke_only = a.smoke_only or a.ctx == 32768
            if smoke_only:
                prefix = "KVHOST_SMOKE_ONLY=1"
                if a.ctx > 57344:
                    prefix += f" KVHOST_SMOKE_CTX={a.ctx}"
            elif a.smoke_job and re.fullmatch(r"1000-kvhost-[a-z0-9-]+", a.smoke_job):
                prefix = f"KVHOST_REQUIRE_SMOKE_JOB={a.smoke_job}"
            else:
                p.error("model measurement needs a prior smoke job ID")
            cmd = f"{prefix} bash {HERE}/run-check.sh {name}"
        else:
            if a.timeout <= 600:
                p.error("context jobs need time for model startup and cleanup")
            cmd = f"CTX_DEADLINE={a.timeout-600} bash {LADDER}/run-step.sh ctx {name} {a.ctx}"
        # The queue watchdog participates in the deployment's backup-window guard.
        publish(EVAL / f"queue/1000-kvhost-{a.job}.job",
                f"#!/bin/bash\n# evalq: timeout={a.timeout} est={a.est} idle={a.timeout} lock=yes containers=eval-srv-{name}\n{cmd}\n")


if __name__ == "__main__":
    main()
