#!/usr/bin/env python3
"""Queue 27B probability probes for one backend setting at a time."""
import argparse
from pathlib import Path
import re

ROOT = Path.home() / "noevia-work"
EVAL = ROOT / "evals"
HERE = Path(__file__).resolve().parent
PLAIN = "ladder-speed2-dense-q8-plain"
DRAFT = "ladder-qwen38-27b-q4-2gpu-tensor-kvq8-g1bias-ub1024"
SUSPECTS = {
    "control": "",
    "dnn0": "GGML_SYCL_ENABLE_DNN=0",
    "chunks0": "GGML_SYCL_XCHG_CHUNKS=0",
    "sdpa0": "GGML_SYCL_FA_ONEDNN=0",
    "fusion0": "GGML_SYCL_ENABLE_FUSION=0",
}


def create(path, text):
    if path.exists():
        raise FileExistsError(path)
    stage = path.with_name("." + path.name + ".speed3-new")
    with stage.open("x") as output:
        output.write(text)
    stage.replace(path)


def configure(name, source, setting):
    body = (EVAL / "models" / f"{source}.conf").read_text()
    if setting:
        env = setting.split("=", 1)[0]
        body = re.sub(rf" -e {re.escape(env)}=[^ \"\n]*", "", body)
        body, n_env = re.subn(r'^DENV="([^"]*)"$', rf'DENV="\1 -e {setting}"', body, flags=re.M)
        if n_env != 1:
            raise ValueError(f"expected one DENV in {source}")
    create(EVAL / "models" / f"{name}.conf", body)


def queue(key, config, step, repeat, require_draft=False):
    if step == "smoke":
        env = "CAPTURE_TOKENS=16"
        limits = "timeout=900 est=4 idle=600"
    else:
        env = "SPEED3_FIRST_LOGPROBS=1"
        limits = "timeout=1700 est=11 idle=1100"
    if require_draft:
        env += " REQUIRE_DRAFT=1"
    job = f"0900-speed3-{key}-{config.removeprefix('ladder-speed3-')}-{step}-{repeat}"
    create(EVAL / "queue" / f"{job}.job",
           f"#!/bin/bash\n# evalq: {limits} lock=yes containers=eval-srv-{config}\n"
           f"{env} bash {HERE}/run-arm.sh {config} {step} {repeat}\n")
    print(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("isolate", "wider-mtp"))
    parser.add_argument("settings", nargs="+", choices=tuple(SUSPECTS))
    args = parser.parse_args()
    if args.phase == "isolate":
        for i, label in enumerate(args.settings):
            config = f"ladder-speed3-dense-plain-{label}"
            configure(config, PLAIN, SUSPECTS[label])
            queue(f"04a{i}", config, "smoke", "first")
            queue(f"04b{i}", config, "timing", "first")
            queue(f"04c{i}", config, "timing", "repeat")
    else:
        for i, label in enumerate(args.settings):
            for draft in (False, True):
                config = f"ladder-speed3-dense-wide-{label}-{'d2' if draft else 'plain'}"
                source = DRAFT
                configure(config, source, SUSPECTS[label])
                if not draft:
                    path = EVAL / "models" / f"{config}.conf"
                    marker = " --spec-type draft-mtp --spec-draft-n-max 2"
                    body = path.read_text()
                    if body.count(marker) != 1:
                        raise ValueError(f"no MTP flags in {source}")
                    stage = path.with_name("." + path.name + ".draftless")
                    with stage.open("x") as output:
                        output.write(body.replace(marker, ""))
                    stage.replace(path)
                suffix = f"{i}{int(draft)}"
                queue("06a" + suffix, config, "smoke", "first", draft)
                queue("06b" + suffix, config, "timing", "first", draft)
                queue("06c" + suffix, config, "timing", "repeat", draft)


if __name__ == "__main__":
    main()

