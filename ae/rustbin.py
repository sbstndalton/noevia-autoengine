"""Locate a built Rust binary of this repo. Since 2026-11-13 05:50Z the host's cargo shim (~/bin/cargo, owner-directed)
puts every target dir on the models SSD: /srv/noevia-models/cargo-targets/<repo dir name>/. An old in-tree
rust/<crate>/target/ may still exist, so the newest existing candidate wins (a stale binary must never shadow a fresh one)."""
from __future__ import annotations

import os
import subprocess

AE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHARED_ROOT = "/srv/noevia-models/cargo-targets"


def _repo_name() -> str:
    try:
        top = subprocess.run(["git", "-C", AE, "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                             timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        top = ""
    return os.path.basename(top or AE)


def candidates(crate: str, name: str | None = None, profile: str = "release") -> list[str]:
    name = name or crate
    out = []
    if os.environ.get("CARGO_TARGET_DIR"):
        out.append(os.path.join(os.environ["CARGO_TARGET_DIR"], profile, name))
    out.append(os.path.join(SHARED_ROOT, _repo_name(), profile, name))
    out.append(os.path.join(AE, "rust", crate, "target", profile, name))
    return out


def find(crate: str, name: str | None = None) -> str:
    """Newest existing binary, else the first candidate (callers check existence)."""
    have = [p for p in candidates(crate, name) if os.path.isfile(p) and os.access(p, os.X_OK)]
    if not have:
        return candidates(crate, name)[0]
    return max(have, key=os.path.getmtime)
