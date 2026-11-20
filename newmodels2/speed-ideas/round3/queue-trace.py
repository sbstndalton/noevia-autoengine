#!/usr/bin/env python3
"""Stage native token and tensor tracing probes. Use after publishing the copy-only image."""
import argparse
from pathlib import Path
import re
import subprocess

WORK = Path.home() / "noevia-work"
EVAL = WORK / "evals"
HERE = Path(__file__).resolve().parent
BASE = "ladder-speed2-dense-q8-plain"
CASES = "4096-3 14336-3"


def create(path, body):
    if path.exists():
        raise FileExistsError(path)
    stage = path.with_name("." + path.name + ".speed3-trace-new")
    with stage.open("x") as output:
        output.write(body)
    stage.replace(path)


def job(key, config, step, label, draft, arguments):
    basename = f"0900-speed3-{key}-{config.removeprefix('ladder-speed3-')}-{step}-{label}"
    minutes, timeout = (4, 1000) if step == "smoke" else (12, 2400)
    prefix = "REQUIRE_DRAFT=1 " if draft else ""
    create(EVAL / "queue" / (basename + ".job"),
           f"#!/bin/bash\n# evalq: timeout={timeout} est={minutes} idle=1200 lock=yes containers=eval-srv-{config}\n"
           f"{prefix}{arguments} bash {HERE}/run-arm.sh {config} {step} {label}\n")
    print(basename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=("a", "b", "c", "d", "e", "f"))
    parser.add_argument("--order", default=10, type=int)
    parser.add_argument("--subgraph", type=int)
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("--wide", action="store_true", help="Use 1024 instead of 512 ubatch")
    parser.add_argument("--measure", action="store_true", help="Disable trace and time the full 96-token suite")
    parser.add_argument("--draft", choices=("both", "plain", "d2"), default="both")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--zero-proposals", action="store_true", help="Initialize MTP and suppress all proposals")
    args = parser.parse_args()

    image = f"autoengine-llama:5f60181-speed-r3-{args.tag}"
    subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", image], check=True)
    if any(not re.fullmatch(r"[A-Z][A-Z0-9_]*=[a-zA-Z0-9,._:-]+", value) for value in args.env):
        parser.error("invalid additional environment variable")
    cases = args.case or CASES.split()
    if any(not re.fullmatch(r"(4096|14336)-[1-3]", case) for case in cases):
        parser.error("invalid case")
    order = f"{args.order:02d}"
    base = (EVAL / "models" / (BASE + ".conf")).read_text().replace("autoengine-llama:5f60181-master", image)
    if args.wide:
        base = base.replace("-ub 512", "-ub 1024")
    if not args.measure:
        args.env.append("GGML_META_TRACE=1")
        if args.subgraph is not None:
            args.env.append(f"GGML_META_TRACE_SUBGRAPH={args.subgraph}")
    for setting in args.env:
        name = setting.split("=", 1)[0]
        base = re.sub(rf" -e {re.escape(name)}=[^ \"\n]*", "", base)
        base, count = re.subn(r'^DENV="([^"]*)"$', rf'DENV="\1 -e {setting}"', base, flags=re.M)
        if count != 1:
            raise ValueError(f"found {count} DENV lines")

    arms = (False, True) if args.draft == "both" else (args.draft == "d2",)
    for draft in arms:
        suffix = "d2" if draft else "plain"
        body = base
        if draft:
            spec = " --spec-type draft-mtp --spec-draft-n-max 2"
            if args.zero_proposals:
                spec += " --spec-draft-p-min 1.01"
            body = re.sub(r'^EXTRA="([^"]*)"$', rf'EXTRA="\1{spec}"', base, flags=re.M)
        config = f"ladder-speed3-{order}-{suffix}"
        create(EVAL / "models" / f"{config}.conf", body)
        require_draft = draft and not args.zero_proposals
        job(order + "a", config, "smoke", "first", require_draft, "CAPTURE_TOKENS=16")
        sizes = " ".join(sorted({case.split("-", 1)[0] for case in cases}, key=int))
        timing = f"CAPTURE_TOKENS=8 SPEED3_PROBS=5 SPEED3_CASES='{' '.join(cases)}' SPEED2_SIZES='{sizes}'"
        if args.measure:
            timing = "CAPTURE_TOKENS=96 SPEED3_FIRST_LOGPROBS=1"
        for index, label in (("b", "first"), ("c", "repeat")):
            job(order + index, config, "timing", label, require_draft, timing)


if __name__ == "__main__":
    main()

