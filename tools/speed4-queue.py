#!/usr/bin/env python3
"""Stage smoke and long native-token probes for the isolated B50 speed round."""
import argparse
from pathlib import Path
import re
import shlex
import subprocess

WORK = Path.home() / "noevia-work"
EVAL = WORK / "evals"
RUNNER = Path(__file__).resolve().with_name("speed4-run-arm.sh")


def publish(path, body):
    if path.exists():
        raise FileExistsError(path)
    stage = path.with_name(f".{path.name}.speed4-new")
    with stage.open("x") as output:
        output.write(body)
    stage.replace(path)


def named_job(name, conf, step, estimate, timeout, env):
    command = shlex.join(["env", *env, "bash", str(RUNNER), conf, step, name])
    publish(EVAL / "queue" / f"{name}.job",
            f"#!/bin/bash\n# evalq: timeout={timeout} est={estimate} idle=1200 lock=yes containers=eval-srv-{conf}\n"
            f"{command}\n")
    print(name)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", help="evaluate one uniquely named experiment arm")
    cli.add_argument("--image", required=True)
    cli.add_argument("--model", choices=("dense", "flash"), default="dense")
    cli.add_argument("--draft", action="store_true")
    cli.add_argument("--sizes", type=int, nargs="+", default=[49152])
    cli.add_argument("--case", action="append", default=[])
    cli.add_argument("--env", action="append", default=[])
    cli.add_argument("--expect-load", help="require this server log line in both smoke and timing")
    cli.add_argument("--tokens", type=int, default=96)
    cli.add_argument("--trace", action="store_true", help="capture five ranked target log probabilities")
    cli.add_argument("--ubatch", type=int, choices=(512, 1024), default=1024)
    cli.add_argument("--repeats", type=int, choices=(1, 2), default=1)
    args = cli.parse_args()

    if not re.fullmatch(r"[0-9]{2}-[a-z0-9-]+", args.name):
        cli.error("name must start with a two-digit ordering prefix")
    if min(args.sizes) < 49152 or len(set(args.sizes)) != len(args.sizes):
        cli.error("provide unique prompt sizes of at least 49152 tokens")
    if any(not re.fullmatch(r"[1-9][0-9]*-[1-3]", c) or int(c.split("-")[0]) not in args.sizes
           for c in args.case):
        cli.error("case must name a specified size and an index from 1 to 3")
    if any(not re.fullmatch(r"[A-Z][A-Z0-9_]*=[a-zA-Z0-9,._:-]+", e) for e in args.env):
        cli.error("invalid container environment setting")
    if not 1 <= args.tokens <= 256:
        cli.error("generate between 1 and 256 output tokens")
    if not re.fullmatch(r"autoengine-llama:5f60181-(master|speed-r[34]-[a-z])", args.image):
        cli.error("image must be the baseline or a scoped copy-only speed image")
    subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", args.image], check=True)

    conf = f"ladder-speed4-{args.name}"
    config_path = EVAL / "models" / f"{conf}.conf"
    base_name = "ladder-speed2-dense-q8-plain"
    if args.model == "flash":
        if not args.draft:
            cli.error("use the existing Flash-Next MTP head")
        base_name = "ladder-flashnext-iq3xxs-2gpu-mtphead"
    base = (EVAL / "models" / f"{base_name}.conf").read_text()
    base = re.sub(r"^IMG=[^\n]*$", f"IMG={args.image}", base, flags=re.M)
    base = re.sub(r"^CTX=\d+$", f"CTX={max(args.sizes) + 8192}", base, flags=re.M)
    extra = lambda match: re.sub(r" -ub \d+", "", match[1]) + f" -ub {args.ubatch}"
    if args.draft and args.model == "dense":
        base = re.sub(r'^EXTRA="([^"]*)"$', lambda m: f'EXTRA="{extra(m)} --spec-type draft-mtp --spec-draft-n-max 2"',
                      base, flags=re.M)
    else:
        base = re.sub(r'^EXTRA="([^"]*)"$', lambda m: f'EXTRA="{extra(m)}"', base, flags=re.M)
    for setting in args.env:
        name = setting.split("=", 1)[0]
        base = re.sub(rf" -e {re.escape(name)}=[^ \"\n]*", "", base)
        base, count = re.subn(r'^DENV="([^"]*)"$', rf'DENV="\1 -e {setting}"', base, flags=re.M)
        if count != 1:
            raise ValueError("expected exactly one DENV assignment")
    if args.model == "flash":
        base += "\nGPU2_GPU0_BUDGET_MIB=4500\n"

    requests = len(args.case) or 3 * len(args.sizes)
    estimate = 2 + requests * (6 if args.model == "flash" else 4)
    queued = sum(int(est[0]) for path in (EVAL / "queue").glob("*.job")
                 if (est := re.findall(r"^# evalq:.*?\best=(\d+)", path.read_text(), re.M)))
    if queued + 3 + args.repeats * estimate > 48 * 60:
        cli.error("total estimated queue would exceed 48 hours")

    stem = f"1100-speed4-{args.name}"
    publish(config_path, base)
    require_load = [f"REQUIRE_LOAD_MARKER={args.expect_load}"] if args.expect_load else []
    named_job(f"{stem}-a-smoke", conf, "smoke", 3, 360, require_load)
    env = [f"TIMING_SIZES={' '.join(map(str, args.sizes))}", f"SPEED4_CASES={' '.join(args.case)}",
           f"CAPTURE_TOKENS={args.tokens}", *require_load]
    if args.draft:
        env.append("REQUIRE_DRAFT=1")
    if args.trace:
        env.append("SPEED4_PROBS=5")
    for char in "bc"[:args.repeats]:
        named_job(f"{stem}-{char}-timing", conf, "timing", estimate, max(900, estimate * 120), env)


if __name__ == "__main__":
    main()
