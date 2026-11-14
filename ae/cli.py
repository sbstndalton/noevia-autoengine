"""autoengine CLI.

  ae probe                         hardware tiers + ceilings inputs (cached measurements merged)
  ae profile GGUF                  model byte accounting from the GGUF header
  ae plan GGUF [--ctx N] [--no-reference] [--save]    ranked variants + the <=3 chosen candidates
  ae enqueue GGUF... [--slot 0110]  save plans and queue one evalq job per model (slots 0110-0149)
  ae run PLAN.json                 (inside the evalq job) measure, gate, seal, update rules, emit
  ae ingest GGUF                   re-run gate/seal/best/rules/emit from the store (idempotent)
  ae status                        best per model + re-tune triggers (model / image / hardware changed)
  ae sizing GGUF [--hot F] [--out F]  S0.5 sizing table from the GGUF header (no GPU)
  ae iter-abab A B [--enqueue|--run]  protocol C1: A,B,A,B in one evalq job, paired verdict (both pairs must agree)
  ae probe-measure [--nvme FILE]   (inside an evalq job) RAM and NVMe bandwidth -> state/hardware-measured.json
GGUF paths are relative to /srv/noevia-models (absolute paths under it are accepted).
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import re
import shutil
import subprocess
import sys

from .model import load_profile, GiB
from .planner import base_config
from .plan_backend import plan
from .probe import probe, save_measured
from .rules import Rules
from .store import Store, model_key

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_ROOT = "/srv/noevia-models"
EVALQ = os.path.expanduser("~/noevia-work/evals/bin/evalq")
QUEUE = os.path.expanduser("~/noevia-work/evals/queue")
SLOTS = range(110, 150)


def rel(gguf: str) -> str:
    g = os.path.abspath(gguf) if os.path.isabs(gguf) else gguf
    return os.path.relpath(g, MODELS_ROOT) if g.startswith(MODELS_ROOT) else g


def ctx_objects():
    rules = Rules.load(os.path.join(ROOT, "rules.json"))
    hw = probe(os.path.join(ROOT, "state"))
    return rules, hw


def reference_for(rules: Rules, m, g: str) -> dict | None:
    ht = rules.data.get("hand_tuned", {}).get(g)
    if not ht:
        return None
    ref = base_config(m, g, ht["cfg"].get("ctx", rules.fact("ctx_default", 32768)), rules)
    ref.update(copy.deepcopy(ht["cfg"]))
    ref["label"] = "hand-tuned"
    return ref


def do_plan(g: str, ctx: int | None, use_ref: bool, rules: Rules, hw) -> dict:
    m = load_profile(os.path.join(MODELS_ROOT, g))
    ref = reference_for(rules, m, g) if use_ref else None
    p = plan(m, hw, g, rules, ctx=ctx or (ref or {}).get("ctx"), reference=ref)
    p["name"] = m.name
    return p


def print_plan(p: dict) -> None:
    print(f"== {p['name']}  ({p['gguf']}, ctx {p['ctx']})")
    for v in p["variants"]:
        pr = v["predicted"]
        print(f"   {v['label']:30s} tg {pr['tg']:7.2f}  pp {pr['pp']:7.1f}  latency {pr['latency_s']:6.2f}s  "
              f"gpu GiB {pr['per_gpu_gib']}  ts={v.get('tensor_split')} ncm={v.get('n_cpu_moe')}  "
              f"bound={pr['ceiling']['bound']}  eff {pr['eff']['tg']}/{pr['eff']['pp']} ({pr['eff']['tg_basis']})")
    for c in p["candidates"]:
        pr = c["predicted"]
        print(f"  * {c['role']:16s} {c.get('label', ''):30s} tg {pr['tg']:7.2f}  pp {pr['pp']:7.1f}  "
              f"latency {pr['latency_s']:6.2f}s  fit={pr['fit']} {pr['fit_reasons']}")
    if p.get("strata"):
        s = p["strata"]
        print(f"  strata: {s['engine']} servable={s['servable']} fits_ctx={s['fits_ctx']} measured={s['measured']}")
        print(f"          {s['reason']}")
    print(f"  inferssd: {p['inferssd']['status']}: {p['inferssd']['reason']}")


def save_plan(p: dict) -> str:
    d = os.path.join(ROOT, "state", "plans")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, model_key(p["gguf"]) + ".json")
    doc = {k: v for k, v in p.items() if k != "variants"}
    doc["variants_ranked"] = [{"label": v["label"], "predicted": v["predicted"]} for v in p["variants"]]
    with open(path, "w") as f:
        json.dump(doc, f, indent=1, default=str)
    return path


def parse_sets(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep or not k:
            raise SystemExit(f"--set wants KEY=VALUE, got {it!r}")
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def shared_counter() -> int:
    """Next free 4-digit number after the highest 0042-NNNN job in evals/{queue,running,done,failed}."""
    hi = 0
    for f in glob.glob(os.path.expanduser("~/noevia-work/evals/*/0042-*.job")):
        m = re.match(r"^0042-(\d{4})", os.path.basename(f))
        if m and os.path.basename(os.path.dirname(f)) in ("queue", "running", "done", "failed"):
            hi = max(hi, int(m.group(1)))
    return hi + 1


def free_slot(start: int) -> int:
    used = {int(m.group(1)) for f in glob.glob(os.path.expanduser("~/noevia-work/evals/*/*.job"))
            if (m := re.match(r"^(?:\d{4}-)?(\d{4})-ae-", os.path.basename(f)))}
    for s in SLOTS:
        if s >= start and s not in used:
            return s
    raise SystemExit("no free evalq slot in 0110-0149")


def enqueue(path: str, mkey: str, est: int, timeout: int, idle: int, slot: int, nvme_probe: str | None) -> str:
    name = "ae-" + re.sub(r"[^a-z0-9]+", "-", mkey.lower())[:40].strip("-")
    cmd = f"cd {ROOT} && python3 -m ae.cli run {path}"
    if nvme_probe:
        cmd = f"cd {ROOT} && {{ timeout 600 python3 -m ae.cli probe-measure --nvme {nvme_probe} || true; }} && " \
              f"python3 -m ae.cli run {path}"
    out = subprocess.run([EVALQ, "add", name, "--timeout", str(timeout), "--est", str(est), "--idle", str(idle),
                          "--containers", "ae-run,ae-ppl,ae-strata", "--", cmd], capture_output=True, text=True, timeout=60)
    m = re.search(r"queued (\S+)", out.stdout)
    if not m:
        raise SystemExit(f"evalq add failed: {out.stdout} {out.stderr}")
    src = m.group(1)
    if not os.path.isabs(src):
        src = os.path.join(os.path.expanduser("~/noevia-work/evals"), src)
    dst = os.path.join(os.path.dirname(src), f"0042-{slot:04d}-{name}.job")   # finished work jumps the queue (owner 08:35Z)
    shutil.move(src, dst)
    return dst


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ae", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("probe")
    s = sub.add_parser("live-test", help="b50live: scripted live-test runner (tools/live_test.py; args pass through)")
    s.add_argument("rest", nargs=argparse.REMAINDER)
    s = sub.add_parser("profile"); s.add_argument("gguf")
    s = sub.add_parser("plan"); s.add_argument("gguf"); s.add_argument("--ctx", type=int)
    s.add_argument("--no-reference", action="store_true"); s.add_argument("--save", action="store_true")
    s = sub.add_parser("enqueue"); s.add_argument("gguf", nargs="+"); s.add_argument("--slot", type=int, default=110)
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--probe-nvme", help="first job also measures RAM/NVMe bandwidth (read-only GGUF on the model drive)")
    s = sub.add_parser("run"); s.add_argument("plan")
    s = sub.add_parser("ingest"); s.add_argument("gguf")
    sub.add_parser("status")
    s = sub.add_parser("probe-measure"); s.add_argument("--nvme")
    s = sub.add_parser("iter-plan"); s.add_argument("step"); s.add_argument("--engine", required=True)
    s.add_argument("--feature", default="engine"); s.add_argument("--note", default="")
    s.add_argument("--models", help="comma-separated slots"); s.add_argument("--slot", type=int, default=114)
    s.add_argument("--enqueue", action="store_true"); s.add_argument("--force-ssd", action="store_true")
    s.add_argument("--extra", default="", help="extra engine flags, space separated")
    s.add_argument("--layout", help="pick the planner variant whose label contains this (e.g. gpu0w-gpu1kv)")
    s.add_argument("--set", action="append", default=[], metavar="KEY=JSON",
                   help="override a config key (n_cpu_moe=34, tensor_split=[41,8], env.NAME=value); repeatable")
    s.add_argument("--from-best", action="store_true", help="base config = the model's rules measured_best config")
    s = sub.add_parser("sizing", help="S0.5: CPU-expert bytes, bytes per expert and route coverage vs bytes (no GPU)")
    s.add_argument("gguf"); s.add_argument("--hot", help="hot.tsv (default: newest state/hotx/*hot*.tsv)")
    s.add_argument("--ncm", help="comma-separated --n-cpu-moe values (default: the model's measured best plus a ladder)")
    s.add_argument("--out", help="write the markdown here (default: print)")
    s = sub.add_parser("iter-run"); s.add_argument("step")
    s = sub.add_parser("iter-abab", help="protocol C1: A,B,A,B in ONE evalq job with the paired verdict")
    s.add_argument("a"); s.add_argument("b"); s.add_argument("--step"); s.add_argument("--metric", default="tg_4k")
    s.add_argument("--enqueue", action="store_true"); s.add_argument("--run", action="store_true")
    s.add_argument("--pre-a", help="host shell before every A run (C1 rule 7: drop / prewarm); stored in abab-plan.json")
    s.add_argument("--pre-b", help="host shell before every B run")
    s.add_argument("--pre", help="host shell before every run (sets both --pre-a and --pre-b unless given)")
    sub.add_parser("promote-pending", help="promote pending measured bests whose config now has a passing G2 gate "
                                           "(state/demoq/report.json; run after tools/demo_quality.py)")
    a = ap.parse_args(argv)

    if a.cmd == "promote-pending":
        from .iterate import promote_pending
        rules = Rules.load(os.path.join(ROOT, "rules.json"))
        done = promote_pending(rules)
        if done:
            rules.save()
        print("promoted:", ", ".join(done) if done else "none")
        return 0
    if a.cmd == "probe":
        hw = probe(os.path.join(ROOT, "state"))
        print(json.dumps(hw.to_dict(), indent=1))
    elif a.cmd == "profile":
        m = load_profile(os.path.join(MODELS_ROOT, rel(a.gguf)))
        d = m.to_dict()
        for k in ("expert_bytes_per_layer", "layer_bytes", "kv_elems_per_layer"):
            d.pop(k)
        d["decode_GiB_per_token"] = round(m.decode_bytes_per_token / GiB, 3)
        d["active_params_B"] = round(m.active_params / 1e9, 2)
        d["kv_bytes_per_token_f16"] = m.kv_bytes_per_token()
        print(json.dumps(d, indent=1))
    elif a.cmd == "plan":
        rules, hw = ctx_objects()
        p = do_plan(rel(a.gguf), a.ctx, not a.no_reference, rules, hw)
        print_plan(p)
        if a.save:
            print("saved", save_plan(p))
    elif a.cmd == "enqueue":
        rules, hw = ctx_objects()
        slot = a.slot
        for g in a.gguf:
            p = do_plan(rel(g), None, True, rules, hw)
            print_plan(p)
            path = save_plan(p)
            tiered = any(c.get("n_cpu_moe") or c.get("tiered_by") for c in p["candidates"])
            est = 90 if tiered else 45
            if a.dry_run:
                print("dry-run: would queue", path)
                continue
            slot = free_slot(slot)
            print("queued", enqueue(path, model_key(p["gguf"]), est=est, timeout=est * 60 + 1800,
                                    idle=1800 if tiered else 1200, slot=slot, nvme_probe=a.probe_nvme))
            a.probe_nvme = None
            slot += 1
    elif a.cmd == "run":
        from .runner import run_plan
        run_plan(a.plan, ROOT)
    elif a.cmd == "ingest":
        from .loop import ingest_model
        print(json.dumps(ingest_model(ROOT, rel(a.gguf)), indent=1, default=str))
    elif a.cmd == "status":
        from .runner import image_ids
        rules, hw = ctx_objects()
        st = Store(os.path.join(ROOT, "state"))
        ids = image_ids(rules.images)
        for mk, b in sorted(st.best().items()):
            try:
                m = load_profile(os.path.join(MODELS_ROOT, b["gguf"]))
                fp = m.fingerprint
            except OSError:
                fp = "missing"
            why = st.staleness(mk, fp, ids, hw.fingerprint())
            print(f"{mk:50s} {b['label']:28s} tg {b['tg']:6.1f} pp {b['pp']:7.1f}  "
                  f"{'RE-TUNE: ' + ', '.join(why) if why else 'current'}")
    elif a.cmd == "iter-plan":
        from .iterate import plan_step
        path = plan_step(a.step, a.engine, a.feature, a.note, a.models.split(",") if a.models else None,
                         a.force_ssd, a.extra.split() if a.extra else None, a.layout, parse_sets(a.set),
                         a.from_best)
        print("plan", path)
        if a.enqueue:
            name = "ae-iter-" + re.sub(r"[^a-z0-9]+", "-", a.step.lower())[:40]
            out = subprocess.run([EVALQ, "add", name, "--timeout", "7200", "--est", "90", "--idle", "1800",
                                  "--containers", "ae-run,ae-ppl,ae-strata", "--",
                                  f"cd {ROOT} && python3 -m ae.cli iter-run {a.step}"],
                                 capture_output=True, text=True, timeout=60)
            src = re.search(r"queued (\S+)", out.stdout).group(1)
            src = src if os.path.isabs(src) else os.path.join(os.path.expanduser("~/noevia-work/evals"), src)
            # lead 08:45Z: one queued job per engineer, numbered from the shared counter (arrival order across engineers)
            dst = os.path.join(os.path.dirname(src), f"0042-{shared_counter():04d}-autoengine-{name[3:]}.job")
            shutil.move(src, dst)
            print("queued", dst)
    elif a.cmd == "live-test":
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import live_test
        sys.exit(live_test.main(a.rest))
    elif a.cmd == "iter-run":
        from .iterate import run_step
        print(json.dumps(run_step(a.step), indent=1, default=str)[:3000])
    elif a.cmd == "sizing":
        from . import sizing
        g = rel(a.gguf)
        m = load_profile(os.path.join(MODELS_ROOT, g))
        rules = Rules.load(os.path.join(ROOT, "rules.json"))
        dflt = int(((rules.measured_best.get(model_key(g)) or {}).get("config") or {}).get("n_cpu_moe") or 0) or m.n_layers
        ladder = sorted({int(x) for x in a.ncm.split(",")} | {dflt}) if a.ncm else \
            sorted({n for n in (0, m.n_layers // 2, dflt - 8, dflt - 4, dflt, m.n_layers) if 0 <= n <= m.n_layers})
        hp = sizing.find_hot(ROOT, a.hot)
        txt = sizing.render(m, sizing.read_hot(hp) if hp else None, hp, ladder, dflt, [40, 44, 48, 52, 56],
                            f"Sizing table: {m.name}")
        if a.out:
            with open(a.out, "w") as f:
                f.write(txt)
            print("wrote", a.out)
        else:
            print(txt)
    elif a.cmd == "iter-abab":
        from .iterate import abab_step_name, format_abab, plan_abab, run_abab
        step = a.step or abab_step_name(a.a, a.b)
        if a.run:
            print(format_abab(run_abab(a.a, a.b, a.step, a.metric)))
        else:
            print("abab plan", plan_abab(a.a, a.b, a.step, a.metric, a.pre_a or a.pre, a.pre_b or a.pre))
            if a.enqueue:
                name = "ae-abab-" + re.sub(r"[^a-z0-9]+", "-", step.lower())[:40]
                out = subprocess.run([EVALQ, "add", name, "--timeout", "7200", "--est", "60", "--idle", "1800",
                                      "--containers", "ae-run,ae-ppl,ae-strata", "--",
                                      f"cd {ROOT} && python3 -m ae.cli iter-abab {a.a} {a.b} --step {step} "
                                      f"--metric {a.metric} --run"],
                                     capture_output=True, text=True, timeout=60)
                src = re.search(r"queued (\S+)", out.stdout).group(1)
                src = src if os.path.isabs(src) else os.path.join(os.path.expanduser("~/noevia-work/evals"), src)
                dst = os.path.join(os.path.dirname(src), f"0042-{shared_counter():04d}-autoengine-{name[3:]}.job")
                shutil.move(src, dst)
                print("queued", dst)
    elif a.cmd == "probe-measure":
        from .measure_hw import measure_all
        print(json.dumps(save_measured(os.path.join(ROOT, "state"), measure_all(a.nvme)), indent=1))


if __name__ == "__main__":
    main()
