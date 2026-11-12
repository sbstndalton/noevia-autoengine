"""Measured hardware ceilings (run inside an evalq job only: it loads RAM bandwidth and the NVMe).

RAM: tools/membw.c (multi-threaded sequential read, best of 5, 2 GiB buffer).
NVMe: O_DIRECT sequential read of the first 2 GiB of a GGUF on the model drive (read-only).
"""
from __future__ import annotations

import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ram_bw(threads: int = 16) -> float | None:
    src = os.path.join(ROOT, "tools", "membw.c")
    exe = os.path.join(ROOT, "state", "membw")
    os.makedirs(os.path.dirname(exe), exist_ok=True)
    subprocess.run(["gcc", "-O2", "-pthread", "-o", exe, src], check=True, timeout=60)
    best = None
    for t in (8, threads, 24):
        out = subprocess.run(["nice", "-n", "10", exe, "2048", str(t), "5"], capture_output=True, text=True,
                             timeout=120).stdout.split()
        if out:
            v = float(out[0])
            best = v if best is None or v > best else best
    return best


def nvme_seq(path: str, gib: int = 2) -> float | None:
    out = subprocess.run(["dd", f"if={path}", "of=/dev/null", "bs=4M", f"count={gib * 256}", "iflag=direct"],
                         capture_output=True, text=True, timeout=300).stderr
    m = re.search(r"([\d.,]+)\s*([GM])B/s", out)
    if not m:
        return None
    v = float(m.group(1).replace(",", "."))
    return v if m.group(2) == "G" else v / 1000


def measure_all(nvme_file: str | None) -> dict:
    out = {}
    r = ram_bw()
    if r:
        out["ram_bw_gbs"] = r
        out["ram_bw_src"] = "tools/membw.c best of 8/16/24 threads"
    if nvme_file:
        s = nvme_seq(nvme_file)
        if s:
            out["nvme_seq_gbs"] = s          # informational: the planner's nvme tier uses the random-read rate
    return out
