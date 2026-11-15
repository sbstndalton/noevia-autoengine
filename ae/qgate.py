"""G2 quality evidence for measured_best (lead 2026-11-14 16:49Z): a learned config is promoted only after the
tools/demo_quality.py gate (G2 logprobs within its criteria + smoke) has passed for that config.

Evidence = a row of state/demoq/report.json whose candidate arm passed (not a reference-only row), where the arm's
saved JSON ran the same image ref and the same config. Same config = the keys in MATCH_KEYS, the full env and the
draft spec type / n_max; ctx and extra_args may differ (the gate runs its own context and cache flags).
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMOQ_DIR = os.environ.get("AE_DEMOQ_DIR", os.path.join(ROOT, "state", "demoq"))
MATCH_KEYS = ("gguf", "devices", "split_mode", "tensor_split", "n_cpu_moe", "ubatch", "batch", "kv_type")


def _spec(cfg: dict):
    s = cfg.get("spec") or None
    return (s.get("type"), s.get("n_max")) if isinstance(s, dict) else None


def same_config(a: dict, b: dict) -> bool:
    return (all(a.get(k) == b.get(k) for k in MATCH_KEYS) and (a.get("env") or {}) == (b.get("env") or {})
            and _spec(a) == _spec(b))


def g2_pass(cfg: dict, image_ref: str, demoq_dir: str | None = None) -> dict | None:
    """The passing G2 row for (image_ref, cfg), as {"step", "cand", "ref", "top1", "kl_mean", "smoke"}; None if there
    is none (no report, no matching arm, or every matching row failed)."""
    d = demoq_dir or DEMOQ_DIR
    try:
        with open(os.path.join(d, "report.json")) as f:
            rows = json.load(f).get("rows", [])
    except (OSError, ValueError):
        return None
    for row in rows:
        cand = row.get("cand")
        if not cand or not row.get("pass") or row.get("mode") == "ref" or not row.get("ref"):
            continue
        try:
            with open(os.path.join(d, f"{cand}.json")) as f:
                arm = json.load(f)
        except (OSError, ValueError):
            continue
        if image_ref not in (arm.get("argv") or []) or not same_config(arm.get("cfg") or {}, cfg):
            continue
        return {k: row.get(k) for k in ("step", "cand", "ref", "top1", "kl_mean", "smoke")}
    return None
