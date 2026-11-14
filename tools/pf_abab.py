#!/usr/bin/env python3
"""b50-prefetch ABAB: the SSD sink's router-hint prefetch on (A, GGML_AE_PREFETCH unset) vs off (B, =0) on the
SSD-tier Flash-Next IQ3_XXS config of 040a, same image for both arms (flag flip only).

  python3 tools/pf_abab.py plan IMAGE      # write plan.json of both steps + the ABAB plan (no GPU)
  python3 tools/pf_abab.py report          # verdict + quality + sink prefetch stats from the saved runs

The job (state/pf/pf1-job.sh) builds IMAGE, plans, runs `ae iter-abab ... --run`, then reports. Quality gate: the four
smoke scores within 1, and A-vs-B top-1 agreement on G2 no worse than the A1-vs-A2 floor (Flash-Next is not bit-reproducible run to
run, research/DEMO-QUALITY.md on branch b50q). stdlib only.
"""
from __future__ import annotations

import copy
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ae.quality import compare_g2  # noqa: E402

BASE_STEP = "040a-v1-flashnext-default"
STEP_A, STEP_B = "pf1a-flashnext-ssd-hint-on", "pf1b-flashnext-ssd-hint-off"
ABAB = os.environ.get("PF_ABAB_STEP", "pf1-flashnext-ssd-hint-abab")   # pf1r: the quiet-host re-run
ENGINE = "ae-llama-pf"
ITER = os.path.join(ROOT, "state", "iterations")
SSD_MOUNT_RE = re.compile(r"^.*/state/ssd/([^:]+):/ae/ssd:ro$")


def step_plan(base: dict, step: str, image: str, env_extra: dict, note: str) -> dict:
    """040a's plan on IMAGE with env_extra added; the SSD manifest mount points into this worktree."""
    p = copy.deepcopy(base)
    p.update(step=step, engine=ENGINE, feature="b50-prefetch", created=time.time(), baseline_step=None, note=note)
    p["engines"] = {ENGINE: {"ref": image, "tool": "/app/llama-server"}}
    for m in p["models"]:
        cfg = m["config"]
        cfg["image"] = ENGINE
        cfg["env"] = {**(cfg.get("env") or {}), **env_extra}
        mounts = []
        for x in cfg.get("mounts") or []:
            hit = SSD_MOUNT_RE.match(x)
            mounts.append(f"{ROOT}/state/ssd/{hit.group(1)}:/ae/ssd:ro" if hit else x)
        cfg["mounts"] = mounts
    return p


def write_plans(image: str) -> list[str]:
    with open(os.path.join(ITER, BASE_STEP, "plan.json")) as f:
        base = json.load(f)
    out = []
    for step, env, note in ((STEP_A, {}, "router-hint prefetch ON (GGML_AE_PREFETCH unset = today)"),
                            (STEP_B, {"GGML_AE_PREFETCH": "0"}, "router-hint prefetch OFF (GGML_AE_PREFETCH=0)")):
        d = os.path.join(ITER, step)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "plan.json")
        with open(path, "w") as f:
            json.dump(step_plan(base, step, image, env, f"b50-prefetch on {image}: {note}"), f, indent=1)
        out.append(path)
    return out


PREFETCH_RE = re.compile(r"\[kimi_cpu_sink_prefetch\] reason=destroy (.*)")
CACHE_RE = re.compile(r"\[kimi_cpu_sink_cache\] reason=before_destroy (.*)")


def kv(text: str) -> dict:
    out = {}
    for tok in text.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = [int(x) for x in v.split(",")] if "," in v else int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


def sink_stats(log_text: str) -> dict:
    """Decode-side sink numbers of one run: prefetch use and RAM-cache misses (both at teardown)."""
    s: dict = {}
    pf = PREFETCH_RE.findall(log_text)
    if pf:
        p = kv(pf[-1])
        s.update({k: p.get(k) for k in ("issued", "hits", "unused", "reader_bytes", "spill_us", "width")})
        nr, nv = p.get("novel_routed_r"), p.get("novel_r")
        if isinstance(nr, int):
            nr, nv = [nr], [nv]
        if nr and nv:
            s["novel_routed"], s["novel"] = sum(nr), sum(nv)
    ca = CACHE_RE.findall(log_text)
    if ca:
        c = kv(ca[-1])
        s.update(cache_hits=c.get("hits"), cache_misses=c.get("misses"))
    return s


def report(step_dir: str) -> dict:
    runs = {}
    for name in sorted(os.listdir(step_dir)):
        m = re.match(r"(.+)\.([AB]\d)\.json$", name)
        if m:
            with open(os.path.join(step_dir, name)) as f:
                runs[m.group(2)] = (m.group(1), json.load(f))
    rows, g2 = [], {}
    for tag in ("A1", "B1", "A2", "B2"):
        if tag not in runs:
            continue
        mk, r = runs[tag]
        log = os.path.join(step_dir, mk, tag, "server.log")
        stats = sink_stats(open(log, errors="replace").read()) if os.path.exists(log) else {}
        rows.append({"tag": tag, "tg": r.get("tg"), "tg_4k": r.get("tg_4k"), "tg_cold": r.get("tg_tier_warmup"),
                     "pp": r.get("pp"), "acc": r.get("draft_acceptance"), "smoke": (r.get("smoke") or {}).get("score"),
                     "error": r.get("error"), **stats})
        g2[tag] = r.get("g2_steps") or []
    q = {}
    for x, y in (("A1", "A2"), ("B1", "B2"), ("A1", "B1"), ("A2", "B2")):
        if g2.get(x) and g2.get(y):
            q[f"{x}-{y}"] = compare_g2(g2[x], g2[y])
    gate = None
    if all(k in q for k in ("A1-A2", "A1-B1", "A2-B2")):
        floor = q["A1-A2"]["top1"]
        ab = min(q["A1-B1"]["top1"], q["A2-B2"]["top1"])
        # prefetch changes what is resident, never what is computed: A vs B may differ only by the run-to-run noise
        smokes = [r["smoke"] for r in rows if r["smoke"] is not None]
        gate = {"floor_top1": floor, "ab_top1_min": ab, "smokes": smokes,
                "pass": ab >= floor - 0.01 and len(smokes) == 4 and max(smokes) - min(smokes) <= 1}
    out = {"rows": rows, "quality": q, "gate": gate}
    ab = os.path.join(step_dir, "abab.json")
    if os.path.exists(ab):
        with open(ab) as f:
            out["abab"] = {k: v for k, v in (json.load(f).get("models") or [{}])[0].items() if k not in ("runs", "learned")}
    return out


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if a[:1] == ["plan"] and len(a) == 2:
        for p in write_plans(a[1]):
            print("wrote", p)
        return 0
    if a[:1] == ["report"]:
        r = report(os.path.join(ITER, ABAB))
        path = os.path.join(ROOT, "state", "pf", ABAB.split("-")[0] + "-report.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(r, f, indent=1)
        print(json.dumps(r, indent=1))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
