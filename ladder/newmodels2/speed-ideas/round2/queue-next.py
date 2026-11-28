#!/usr/bin/env python3
"""Generate round-two evalq jobs for dense exactness and multi-slot measurements."""
import argparse
from pathlib import Path
import re


W = Path.home() / "noevia-work"
EV = W / "evals"
ROUND = W / "agents/newmodels2/speed-ideas/round2"
DENSE = "ladder-qwen38-27b-q4-2gpu-tensor-kvq8-g1bias"


def write(path, body):
    if path.exists():
        raise FileExistsError(path)
    staging = path.with_name(path.name + ".speed2-new")
    with staging.open("x") as output:
        output.write(body)
    staging.replace(path)


def config(name, source, enabled=None, kvt=None, env=None, slots=None):
    raw = (EV / "models" / (source + ".conf")).read_text()
    body = "\n".join(line for line in raw.splitlines() if not line.startswith("#")) + "\n"
    if enabled is False:
        body = body.replace(" --spec-type draft-mtp --spec-draft-n-max 2", "")
    elif isinstance(enabled, str):
        body = re.sub(r'^EXTRA="([^"]*)"$', lambda m: f'EXTRA="{m[1]} {enabled}"', body, flags=re.M)
    if kvt:
        body = body.replace("-ctk q8_0 -ctv q8_0", f"-ctk {kvt} -ctv {kvt}")
    if env:
        body = re.sub(r'^DENV="([^"]*)"$', lambda m: f'DENV="{m[1]} -e {env}"', body, flags=re.M)
    if slots:
        body = body.replace("CTX=32768", "CTX=131072")
        if "GPU2_GPU0_BUDGET_MIB=" in body:
            body = re.sub(r"^GPU2_GPU0_BUDGET_MIB=\d+$", "GPU2_GPU0_BUDGET_MIB=10240", body, flags=re.M)
        else:
            body += "GPU2_GPU0_BUDGET_MIB=10240\n"
        if "flash" in name:
            # Keep the 4,500 MiB placement target of the tune while testing the
            # owner-approved 10,240 MiB guard under concurrent scratch use.
            body = re.sub(r"^GPU2_CUSHION_MIB=\d+\n", "", body, flags=re.M)
            original_cushion = re.search(r"^GPU2_CUSHION_MIB=(\d+)$", raw, flags=re.M)
            original_cushion = int(original_cushion[1]) if original_cushion else 512
            body += f"GPU2_CUSHION_MIB={10240 - 4500 + original_cushion}\n"
    write(EV / "models" / (name + ".conf"), body)


def pair(order, name, smoke_env, timing_env, est, timeout):
    for suffix, step, limit, minutes, env in [
        ("a", "smoke", 900, 6, smoke_env + " CAPTURE_TOKENS=16"),
        ("b", "timing", timeout, est, timing_env),
    ]:
        key = f"0800-speed2-{order}{suffix}-{name.removeprefix('ladder-speed2-')}-{step}"
        write(EV / "queue" / (key + ".job"),
              f"#!/bin/bash\n# evalq: timeout={limit} est={minutes} idle=1100 lock=yes containers=eval-srv-{name}\n"
              f"{env} bash {ROUND}/run-extra.sh {name} {step} first\n")
        print(key)


def dense():
    for i, (tag, kvt, enabled, draft) in enumerate([
        ("q8-plain", None, False, 0),
        ("q8-d2", None, True, 1),
        ("q8-no-proposals", None, "--spec-draft-p-min 1.01", 0),
        ("f16-plain", "f16", False, 0),
        ("f16-d2", "f16", True, 1),
        ("q8-d1", None, "--spec-draft-n-max 1", 1),
    ]):
        name = f"ladder-speed2-dense-{tag}"
        config(name, DENSE, enabled=enabled, kvt=kvt)
        phase = f"REQUIRE_DRAFT={draft}"
        pair(20 + i, name, phase, phase + " SPEED2_DIAG=1 CAPTURE_TOKENS=96", 9, 1200)


def slots(model, source):
    for n in [1, 2, 4]:
        name = f"ladder-speed2-{model}-slots{n}"
        config(name, source, slots=n)
        phase = f"SPEED2_SLOTS={n} REQUIRE_DRAFT=1"
        measure = phase + " SPEED2_SLOTS_RUN=1"
        if n > 1:
            measure += f" SPEED2_STRESS_SIZE={114688 // n}"
        pair((30 if model == "dense" else 34) + n, name, phase, measure, 23, 2700)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["dense", "slots", "relay", "prefill", "same-matvec"])
    parser.add_argument("--flash-conf")
    args = parser.parse_args()
    if args.phase == "dense":
        dense()
    elif args.phase == "slots":
        if not args.flash_conf or not re.fullmatch(r"ladder-speed2-flash-[a-z0-9-]+", args.flash_conf):
            parser.error("provide the selected Flash-Next configuration")
        slots("dense", DENSE)
        slots("flash", args.flash_conf)
    elif args.phase == "prefill":
        name = "ladder-speed2-dense-ub1024"
        config(name, DENSE, enabled="-ub 1024")
        pair(44, name, "REQUIRE_DRAFT=1", "REQUIRE_DRAFT=1 CAPTURE_TOKENS=96", 9, 1200)
    elif args.phase == "same-matvec":
        for i, (tag, enabled, draft) in enumerate([("plain", False, 0), ("d2", True, 1)]):
            name = f"ladder-speed2-dense-unified-matvec-{tag}"
            config(name, DENSE, enabled=enabled, env="GGML_SYCL_ENABLE_ESIMD=0")
            phase = f"REQUIRE_DRAFT={draft}"
            pair(26+i, name, phase, phase + " SPEED2_DIAG=1 CAPTURE_TOKENS=96", 9, 1200)
    else:
        name = "ladder-speed2-dense-relay"
        config(name, DENSE, env="GGML_SYCL_B50LINK=2")
        phase = """REQUIRE_DRAFT=1 REQUIRE_LOAD_MARKER='b50link xchg: active'"""
        pair(45, name, phase, phase + " CAPTURE_TOKENS=96", 9, 1200)


if __name__ == "__main__":
    main()

