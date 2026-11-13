"""Drop-in replacements for ae.planner.plan / ae.planner.predict that run the Rust planner (rust/ae-plan, parity-tested in
tests/test_rust_plan.py). Same signatures, same JSON; the rules and hardware objects are handed over as temp files so the
binary plans exactly what the caller would have planned. The GGUF is read by the binary itself (header only)."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile

AE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get("AE_PLAN_BIN", os.path.join(AE, "rust", "ae-plan", "target", "release", "ae-plan"))
MODELS_ROOT = "/srv/noevia-models"


def _rel(gguf: str) -> str:
    """Path relative to MODELS_ROOT when it lies under it (a sibling such as /srv/noevia-models2 is left alone)."""
    g = os.path.abspath(gguf) if os.path.isabs(gguf) else gguf
    return os.path.relpath(g, MODELS_ROOT) if g == MODELS_ROOT or g.startswith(MODELS_ROOT + os.sep) else g


def _run(args: list[str], rules, hw, files: dict[str, object]) -> dict:
    with tempfile.TemporaryDirectory(prefix="ae-plan-") as d:
        def dump(name, doc):
            p = os.path.join(d, name)
            with open(p, "w") as f:
                json.dump(doc, f)
            return p
        cmd = [BIN, *args, "--root", AE, "--rules", dump("rules.json", rules.data), "--hw", dump("hw.json", hw.to_dict())]
        for flag, doc in files.items():
            cmd += [flag, dump(flag.strip("-") + ".json", doc)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise RuntimeError(f"ae-plan failed: {r.stderr.strip()[:500]}")
    return json.loads(r.stdout)


def plan(m, hw, gguf_rel: str, rules, ctx: int | None = None, reference: dict | None = None,
         available_images: list[str] | None = None, budget: int = 3) -> dict:
    """ae.planner.plan(...) via ae-plan. `m` is accepted for signature parity; the binary profiles the GGUF itself."""
    # planner.plan resolves ctx as `ctx or rules.fact("ctx_default", 32768)`, never from the reference; ae-plan without
    # --ctx would take a --reference document's ctx (the cli.do_plan behaviour), so the shim always passes it
    args = ["plan", _rel(gguf_rel), "--budget", str(budget), "--ctx", str(ctx or rules.fact("ctx_default", 32768))]
    if available_images is not None:
        args += ["--images", ",".join(available_images)]
    if reference is None:
        args.append("--no-reference")
    p = _run(args, rules, hw, {"--reference": reference} if reference is not None else {})
    p.pop("name", None)          # ae.cli.do_plan adds it; planner.plan does not
    return p


def do_plan(g: str, ctx: int | None, use_ref: bool, rules, hw) -> dict:
    """ae.cli.do_plan via ae-plan (hand-tuned reference from rules.json included)."""
    args = ["plan", g] + (["--ctx", str(ctx)] if ctx else []) + ([] if use_ref else ["--no-reference"])
    return _run(args, rules, hw, {})


def predict(m, hw, cfg: dict, rules) -> dict:
    """ae.planner.predict(...) via ae-plan."""
    return _run(["predict", _rel(m.path)], rules, hw, {"--config": cfg})
