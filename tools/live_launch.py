#!/usr/bin/env python3
"""Build (and optionally run/stop) the live-test container from a sealed iteration plan (b50-sonnet-live).

  python3 tools/live_launch.py print --model 27b                  # the exact docker run, for the runbook
  python3 tools/live_launch.py run --model flashnext   # --memory defaults to the 50g cap   # detached docker run (needs the owner's GPU window)
  python3 tools/live_launch.py warmup [--run-warmup]               # Flash-Next host warm-up + residency record
  python3 tools/live_launch.py stop --name ae-demo

Flags come from ae.launch.server_argv on the sealed plan (041a for 27B, 045d for Flash-Next), so they equal what was
measured, plus the live-window changes: ctx >= 128K, --slot-save-path, a slot dir mount, container name and port.
Refuses names starting with noevia- and ports 18000/18295/18300 unless explicitly the live port.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ae.launch import server_argv  # noqa: E402

# snapshots of the sealed plans (state/ is untracked): 27b = state/iterations/041a-27b-mtp-n2/plan.json,
# flashnext = state/iterations/045d-flashnext-hotx-off-2/plan.json; re-copy at the 08:00Z freeze if the image changes
PLANS = {"27b": "27b.json", "flashnext": "flashnext.json"}
DEFAULT_SLOT_DIR = os.path.expanduser("~/noevia-work/live-slots")
LIVE_PORT = 18300
# Flash-Next live cap (b50-opus-s0, evidence job 0042-0503-b50-opus-s0-cap-abab): 50g with --memory-swap=50g; 40g cannot
# hold 36.6 GB CPU experts + 3.8 GB dense. Cold-start ABAB 16.7-18.5 t/s @4K. The warm-up + 50g pair is not yet measured together.
FLASHNEXT_CAP_GB = 50
# AE_CACHECTL: a newer build (council r1 item 3: --threads); the b50-opus-s0 binary ignores --threads (one reader)
CACHECTL = os.environ.get("AE_CACHECTL") or os.path.expanduser("~/noevia-work/agents/b50-opus-s0-files/cachectl")
PREWARM_THREADS = os.environ.get("AE_PREWARM_THREADS", "8")      # 1 = the old rank-order single reader
FLASHNEXT_GGUF = ("/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/"
                  "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
FLASHNEXT_RANK = os.path.join(ROOT, "state", "hotx", "flashnext-0300-hot.tsv")   # vendored in master (13:10Z clean-up)
FLASHNEXT_NCPUMOE = "42"
DEFAULT_MEMORY_GB = {"flashnext": FLASHNEXT_CAP_GB}


def warmup_cmds() -> tuple[list[str], list[str]]:
    """(prewarm, residency): run on the HOST before each Flash-Next measurement; record the residency output."""
    pre = [CACHECTL, "prewarm", "--gguf", FLASHNEXT_GGUF, "--rank", FLASHNEXT_RANK, "--n-cpu-moe", FLASHNEXT_NCPUMOE,
           "--threads", PREWARM_THREADS]
    res = [CACHECTL, "residency", "--gguf", FLASHNEXT_GGUF, "--n-cpu-moe", FLASHNEXT_NCPUMOE]
    return pre, res
FORBIDDEN_PORTS = {18000, 18295, 11435, 18040, 18080}


def build_argv(model: str, name: str, port: int, ctx: int, slot_dir: str | None, memory_gb: int | None,
               image_ref: str | None, detach: bool = True, root: str = ROOT,
               extra: list[str] | None = None) -> list[str]:
    if name.startswith("noevia-"):
        raise SystemExit("refusing a container name starting with noevia-")
    if port in FORBIDDEN_PORTS:
        raise SystemExit(f"refusing port {port}: production or the ae-run port")
    with open(os.path.join(root, "tools", "live_plans", PLANS[model])) as f:
        plan = json.load(f)
    m = plan["models"][0]
    cfg = json.loads(json.dumps(m["config"]))
    images = json.loads(json.dumps(plan["engines"]))
    if image_ref:
        images[cfg["image"]]["ref"] = image_ref
    cfg["ctx"] = ctx
    if memory_gb is not None:
        cfg["mem_limit_gb"] = memory_gb
    if slot_dir:
        cfg["mounts"] = list(cfg.get("mounts") or []) + [f"{slot_dir}:/slots"]
        cfg["extra_args"] = list(cfg.get("extra_args") or []) + ["--slot-save-path", "/slots"]
    cfg["extra_args"] = list(cfg.get("extra_args") or []) + [x for e in (extra or []) for x in e.split()]
    return server_argv(cfg, images, name, port, alias="ae-demo", detach=detach)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["print", "run", "stop", "warmup"])
    ap.add_argument("--model", choices=sorted(PLANS))
    ap.add_argument("--name", default="ae-demo")
    ap.add_argument("--port", type=int, default=LIVE_PORT)
    ap.add_argument("--ctx", type=int, default=135168, help="llama-server -c (default 132K = 128K + reserve)")
    ap.add_argument("--slot-dir", default=DEFAULT_SLOT_DIR)
    ap.add_argument("--no-slots", action="store_true")
    ap.add_argument("--memory", type=int, help="container --memory(+swap) in GB (default: Flash-Next 50, from b50-opus-s0)")
    ap.add_argument("--run-warmup", action="store_true", help="with `warmup`: execute the prewarm then the residency record")
    ap.add_argument("--image-ref", help="override the engine image tag (the 08:00Z freeze image)")
    ap.add_argument("--extra", action="append", default=[], metavar="'FLAGS'",
                    help="extra llama-server flags from the frozen/fit-probe config, e.g. --extra '--no-kv-offload' (repeatable)")
    a = ap.parse_args(argv)
    if a.cmd == "stop":
        if a.name.startswith("noevia-"):
            raise SystemExit("refusing to stop a noevia-* container")
        return subprocess.run(["docker", "stop", "-t", "30", a.name], timeout=120).returncode
    if a.cmd == "warmup":      # Flash-Next only; host command, runs before the Flash-Next block, never inside the container
        pre, res = warmup_cmds()
        print(" ".join(pre))
        print(" ".join(res))
        if a.run_warmup:
            rc = subprocess.run(pre, timeout=1800).returncode
            out = subprocess.run(res, capture_output=True, text=True, timeout=300)
            print(out.stdout, out.stderr, sep="")
            return rc or out.returncode
        return 0
    if not a.model:
        ap.error("--model is required")
    slot_dir = None if a.no_slots else a.slot_dir
    if slot_dir and a.cmd == "run":
        os.makedirs(slot_dir, exist_ok=True)
    memory = a.memory if a.memory is not None else DEFAULT_MEMORY_GB.get(a.model)
    cmd = build_argv(a.model, a.name, a.port, a.ctx, slot_dir, memory, a.image_ref, extra=a.extra)
    if a.cmd == "print":
        print(" ".join(cmd))
        return 0
    return subprocess.run(cmd, timeout=120).returncode


if __name__ == "__main__":
    sys.exit(main())
