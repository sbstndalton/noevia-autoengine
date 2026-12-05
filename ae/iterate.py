"""Iterative engine improvement (owner 05:00Z): one engine change per step, measured on the fixed benchmark set
(bench/set.json), kept only if faster with the same quality, or the same speed (within noise) while a bigger model
loads and runs. One line per step in ITERATIONS.md; kept steps are committed.

  ae iter-plan STEP --engine KEY [--feature F] [--note TEXT] [--models SLOT,...]   (writes state/iterations/STEP/plan.json, queues a job)
  ae iter-run STEP                                                                 (inside the evalq job)
A step's config per model = the planner's best ggml-path variant for that model, with the step's engine image and
its extra flags; the baseline step uses the stock combo image. Passes are capped at 3 per (model, feature).

  ae iter-abab A B [--step S] [--metric M] [--enqueue]   (plan: A and B are existing iter steps; queues ONE evalq job)
  ae iter-abab A B --run [--step S]                       (inside the job: A,B,A,B per model, paired verdict)
"""
from __future__ import annotations

import copy
import json
import os
import time

from . import c1 as c1mod
from . import qgate
from .model import load_profile
from .planner import config_id, is_ssd_tier, tier_key
from .planner import tier_budget_args as _planner_tier_budget_args
from .plan_backend import plan
from .probe import probe
from .quality import gate
from .rules import Rules
from .store import SealError, Store, model_key

AE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_ROOT = "/srv/noevia-models"


def load_set() -> dict:
    with open(os.path.join(AE, "bench", "set.json")) as f:
        return json.load(f)


def step_dir(step: str) -> str:
    d = os.path.join(AE, "state", "iterations", step)
    os.makedirs(d, exist_ok=True)
    return d


def model_config(gguf: str, engine_key: str, engines: dict, rules: Rules, hw, force_ssd: bool = False,
                 extra: list[str] | None = None, layout: str | None = None) -> dict:
    m = load_profile(os.path.join(MODELS_ROOT, gguf))
    p = plan(m, hw, gguf, rules)
    llama = [x for x in p["variants"] if x["engine"] == "llamacpp"]
    pool = [x for x in llama if x["image"] == "combo"]
    if layout:
        # a layout only another image plans (e.g. ssd-tier on an SSD-tier image) is taken from the plan as is
        pool = [x for x in pool if layout in x["label"]] or [x for x in llama if layout in x["label"]] or pool
    v = pool[0] if pool else p["variants"][0]
    cfg = {k: val for k, val in v.items() if k not in ("label", "predicted", "role")}
    eng = engines[engine_key]
    cfg["image"] = engine_key
    if is_ssd_tier(cfg):
        # planned SSD tier (the 025d config): the plan's flags, the VRAM budgets re-derived for the step's image, the
        # alias TSV built and mounted
        if not any(a == "--ssd-vram-budget" for a in (extra or [])):
            cfg["extra_args"] = with_budget_args(cfg.get("extra_args") or [],
                                                 tier_budget_args(rules, gguf, eng.get("ref", engine_key), cfg))
        from . import ssd_index
        cfg = ssd_index.resolve(cfg, gguf, AE)
    elif (cfg.get("n_cpu_moe") or force_ssd) and eng.get("extra_tiered"):
        from .gguf import shard_paths
        shards = json.dumps(["/m/" + os.path.relpath(x, MODELS_ROOT) for x in shard_paths(os.path.join(MODELS_ROOT, gguf))])
        from . import ssd_index
        idx_dir = os.path.join(AE, "state", "ssd", model_key(gguf))
        ssd_index.build(gguf, idx_dir)                          # alias TSV of every routed expert part
        cfg["mounts"] = [f"{idx_dir}:/ae/ssd:ro"]
        src = json.dumps(["/ae/ssd/experts.tsv"])
        cfg["extra_args"] = [x.replace("{gguf_shards_json}", src) for x in eng["extra_tiered"]]
        if not any(a == "--ssd-vram-budget" for a in (extra or [])):
            cfg["extra_args"] += tier_budget_args(rules, gguf, eng.get("ref", engine_key), cfg)
        cfg["n_cpu_moe"] = 0                # the SSD sink owns every routed expert
        cfg["tiered_by"] = "inferssd-sink"
        cfg["no_warmup"] = True
        cfg["mem_limit_gb"] = cfg.get("mem_limit_gb") or rules.fact("ram_tier_cap_gb", 31)
    cfg["extra_args"] = list(cfg.get("extra_args") or []) + list(extra or [])
    return cfg


def best_config(rules: Rules, gguf: str, engine_key: str, extra: list[str] | None = None) -> dict:
    """`ae iter-plan --from-best`: the model's measured_best config as the base of a step (a one-change ablation of
    the live default), on the step's engine key."""
    mb = rules.measured_best.get(model_key(gguf))
    if not mb or not mb.get("config"):
        raise SystemExit(f"--from-best: no measured_best for {model_key(gguf)}")
    cfg = copy.deepcopy(mb["config"])
    cfg["image"] = engine_key
    cfg["extra_args"] = list(cfg.get("extra_args") or []) + list(extra or [])
    return cfg


def apply_overrides(cfg: dict, overrides: dict | None) -> dict:
    """`ae iter-plan --set k=v`: replace top-level config keys (v is JSON, e.g. n_cpu_moe=34, tensor_split=[41,8]);
    env.K=v sets one env var. The config itself changes, so run records (C1 classes, rules) see the real value."""
    for k, v in (overrides or {}).items():
        if k.startswith("env."):
            cfg["env"] = dict(cfg.get("env") or {})
            cfg["env"][k[4:]] = str(v)
        else:
            cfg[k] = v
    return cfg


def plan_step(step: str, engine_key: str, feature: str, note: str, slots: list[str] | None,
              force_ssd: bool = False, extra: list[str] | None = None, layout: str | None = None,
              overrides: dict | None = None, from_best: bool = False) -> str:
    st = load_set()
    rules = Rules.load(os.path.join(AE, "rules.json"))
    hw = probe(os.path.join(AE, "state"))
    models = [x for x in st["models"] if not slots or any(s and (s == x["slot"] or s in x["gguf"]) for s in slots)]
    engines = dict(st["engines"])
    if from_best:
        # the live image refs (rules.json images) win over the bench set's older ones
        engines.update({k: {"ref": v["ref"], "tool": v.get("tool", "/app/llama-server")}
                        for k, v in rules.images.items() if v.get("ref")})
    doc = {"step": step, "engine": engine_key, "feature": feature, "note": note, "created": time.time(),
           "engines": engines, "models": [], "from_best": bool(from_best), "overrides": overrides or {}}
    for x in models:
        if from_best:
            cfg = best_config(rules, x["gguf"], engine_key, extra)
        else:
            cfg = model_config(x["gguf"], engine_key, engines, rules, hw, force_ssd, extra, layout)
        doc["models"].append({"slot": x["slot"], "gguf": x["gguf"], "predicted_tg": None,
                              "config": apply_overrides(cfg, overrides)})
    from .plan_backend import predict
    for x in doc["models"]:
        try:
            m = load_profile(os.path.join(MODELS_ROOT, x["gguf"]))
            x["predicted_tg"] = predict(m, hw, x["config"], rules).get("tg")
        except Exception:                                          # noqa: BLE001 - prediction is advisory
            x["predicted_tg"] = None
    path = os.path.join(step_dir(step), "plan.json")
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)
    return path


def baseline_result(slot_gguf: str, before_step: str, explicit: str | None = None) -> dict | None:
    """The newest KEPT step's result for this model (the baseline step counts as kept), or the named step's."""
    root = os.path.join(AE, "state", "iterations")
    if explicit:
        rp = os.path.join(root, explicit, model_key(slot_gguf) + ".json")
        if os.path.exists(rp):
            with open(rp) as f:
                return json.load(f)
    best = None
    for st in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        if st >= before_step:
            continue
        d = os.path.join(root, st)
        dec = os.path.join(d, "decision.json")
        if not os.path.exists(dec):
            continue
        with open(dec) as f:
            dj = json.load(f)
        if dj.get("decision") != "keep":
            continue
        rp = os.path.join(d, model_key(slot_gguf) + ".json")
        if os.path.exists(rp):
            with open(rp) as f:
                best = json.load(f)
    return best


def run_step(step: str) -> dict:
    from . import runner
    d = step_dir(step)
    with open(os.path.join(d, "plan.json")) as f:
        doc = json.load(f)
    rules = Rules.load(os.path.join(AE, "rules.json"))
    store = Store(os.path.join(AE, "state"))
    thr = rules.fact("quality_gate")
    noise = rules.fact("noise", 0.03)
    images = dict(rules.images)
    images.update(doc["engines"])
    rows = []
    for x in doc["models"]:
        cfg = x["config"]
        mk = model_key(x["gguf"])
        cid = config_id(dict(cfg, step=step))
        out = os.path.join(d, mk + ".json")
        if os.path.exists(out):
            with open(out) as f:
                res = json.load(f)
        else:
            try:
                store.reserve_pass(mk, cid, feature=doc["feature"])
            except SealError as e:
                runner.log(str(e))
                continue
            m = load_profile(os.path.join(MODELS_ROOT, x["gguf"]))
            ok, why = runner.preflight(rules, float(cfg.get("planned_host_gb") or 0.0))
            if not ok:
                runner.log(f"skip {mk}: {why}")
                continue
            runner.log(f"step {step} {x['slot']} {mk} on {doc['engine']}")
            os.makedirs(os.path.join(d, mk), exist_ok=True)
            res = runner.run_server_candidate(cfg, images, os.path.join(d, mk),
                                              tiered=bool(cfg.get("n_cpu_moe") or cfg.get("tiered_by")),
                                              predicted_tg=x.get("predicted_tg"))
            res["model_bytes"] = m.file_bytes
            if any(k in str(res.get("error")) for k in ("before becoming healthy", "foreign server")):
                store.release_pass(mk, cid, feature=doc["feature"])      # draft: nothing was measured
                res["draft"] = True
            with open(out, "w") as f:
                json.dump(res, f, indent=1, default=str)
        base = baseline_result(x["gguf"], step, doc.get("baseline_step"))
        row = {"slot": x["slot"], "model": mk, "tg": res.get("tg"), "pp": res.get("pp"),
               "ram_peak_gb": res.get("ram_peak_gb"), "vram_gib": res.get("vram_gib"),
               "error": res.get("error"), "smoke": (res.get("smoke") or {}).get("score"),
               "tg_4k": res.get("tg_4k"), "load": (res.get("loadavg_start") or [None])[0],
               "draft_acceptance": res.get("draft_acceptance")}
        if base and base.get("error") and not res.get("error"):
            q = gate(res, None, thr, is_reference=True)
            row["quality"] = q
            row["verdict"] = "keep" if q["pass"] else "revert"     # now loads and runs where the baseline could not
            row["note"] = "runs where the baseline failed: " + str(base.get("error"))[:80]
        elif base and not res.get("error"):
            q = gate(res, base, thr, is_reference=False)
            row["quality"] = q
            row["base"] = {"tg": base.get("tg"), "pp": base.get("pp")}
            rtg = (res["tg"] or 0) / (base.get("tg") or 1)
            rpp = (res["pp"] or 0) / (base.get("pp") or 1)
            row["ratio"] = {"tg": round(rtg, 3), "pp": round(rpp, 3)}
            # lead 04:45Z / Phase 1 goals count decode: a decode win may cost prefill up to pp_noise (tiered prefill is noisy)
            pp_noise = rules.fact("pp_noise", 0.05)
            faster = (rtg > 1 + noise and rpp > 1 - pp_noise) or (rpp > 1 + noise and rtg > 1 - noise)
            same = rtg >= 1 - noise and rpp >= 1 - noise
            bigger = (res.get("model_bytes") or 0) > (base.get("model_bytes") or 0)
            row["verdict"] = ("keep" if q["pass"] and (faster or (same and bigger)) else "revert")
        elif not base and not res.get("error"):
            row["verdict"] = "baseline"
        else:
            row["verdict"] = "revert"
        c1rec = res.get("c1")
        if c1rec:
            row["c1"] = c1mod.summary_line(c1rec)
            if c1rec.get("cache_unstable"):
                row["cache_unstable"] = True
                row["note"] = (row.get("note", "") + "; " if row.get("note") else "") + \
                    "cache-unstable (major faults in the measured window): supports no claim, rerun under C1"
            if c1rec.get("noisy"):
                row["noisy"] = True
                row["note"] = (row.get("note", "") + "; " if row.get("note") else "") + \
                    f"noisy ({c1rec.get('noise_cores')} cores of other work on CPUs {c1mod.NOISE_CPUS} > {c1mod.NOISY_CORES:g} in the window; load max {c1rec.get('load_max_window')}): re-measure"
        swapped = run_swapped(res)
        if swapped and row.get("verdict") in ("keep", "baseline"):
            # owner 22:20Z: a run that swaps (swap shares the NVMe the SSD tier streams from) is a failed run
            row["verdict"] = "revert"
            row["note"] = f"swapped {res['swap_in_mb']} MB: failed run, lower the memory plan"
        rows.append(row)
    verdicts = [r["verdict"] for r in rows]
    decision = "keep" if verdicts and all(v in ("keep", "baseline") for v in verdicts) and \
        any(v in ("keep", "baseline") for v in verdicts) else "revert"
    if any(v == "keep" for v in verdicts) and any(v == "revert" for v in verdicts):
        decision = "keep-partial"   # a model-specific gain: kept as a per-model feature switch
    dj = {"step": step, "baseline_step": doc.get("baseline_step"), "engine": doc["engine"], "feature": doc["feature"], "note": doc["note"],
          "decision": "keep" if decision in ("keep", "keep-partial") else "revert", "detail": decision, "rows": rows,
          "at": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())}
    with open(os.path.join(d, "decision.json"), "w") as f:
        json.dump(dj, f, indent=1, default=str)
    append_iterations(dj)
    dj["learned"] = learn(step)
    return dj


def run_swapped(res: dict) -> bool:
    """team rule (b50-sonnet swapchk.sh, lead 06:31Z): container swap peak > 200 MB or pswpout > 50k pages."""
    cs = res.get("container_swap") or {}
    return (cs.get("peak_mb", 0) > 200 or cs.get("out_mb", 0) > 50000 * 4096 / 2**20) if cs else \
        (res.get("swap_in_mb") or 0) > 256


MEASURED_BEST_YARDSTICK = "ae-speed-v1"
MEASURED_BEST_VOLATILE = ("label", "why", "predicted", "role", "step", "start")


def _quality_passed(step: str, x: dict, res: dict, rules: Rules) -> bool:
    """The step's quality verdict for this model (decision.json row), else the absolute (reference) gate."""
    dp = os.path.join(step_dir(step), "decision.json")
    if os.path.exists(dp):
        with open(dp) as f:
            dj = json.load(f)
        mk = model_key(x["gguf"])
        for row in dj.get("rows", []):
            if row.get("model") == mk and row.get("slot") == x.get("slot") and row.get("quality") is not None:
                return bool(row["quality"].get("pass"))
    return bool(gate(res, None, rules.fact("quality_gate"), is_reference=True).get("pass"))


def _rules_image(rules: Rules, doc: dict, img: str) -> str | None:
    """The rules.images key for a step's engine key (matched by image ref; the step key itself when it is one)."""
    from .planner import ssd_only_image
    ref = (doc.get("engines", {}).get(img) or {}).get("ref") or (rules.images.get(img) or {}).get("ref")
    if not ref:
        return None
    keys = [k for k, v in rules.images.items() if v.get("ref") == ref and not v.get("disabled")]
    if img in keys:
        return img
    keys = [k for k in keys if not ssd_only_image(rules.images[k])]
    return keys[0] if keys else None


def learn_measured_best(rules: Rules, step: str, x: dict, doc: dict, res: dict, run_tag: str = "",
                        quality_step: str | None = None) -> int:
    """A clean ae-speed v1 run (no error, no swap, not cache-unstable, quality passed, decode + @4K + prefill measured)
    whose @4K decode beats the stored measured best for its model by more than the noise fact is a CONFIRMING RUN.
    Protocol C1 rule 5: a config becomes the new measured best only after two confirming runs (two different steps
    or ABAB runs of the same config); the first one waits in rules.measured_best_pending. SSD-tier runs are not
    recorded: their config carries per-run mounts / alias TSV paths the planner cannot replay."""
    cfg = x["config"]
    if res.get("yardstick") != MEASURED_BEST_YARDSTICK or res.get("error") or res.get("draft"):
        return 0
    if not all(isinstance(res.get(k), (int, float)) and res[k] > 0 for k in ("tg", "tg_4k", "pp")):
        return 0                                 # prefill-only / partial measurement
    if run_swapped(res) or cfg.get("tiered_by") or cfg.get("gguf", x["gguf"]) != x["gguf"]:
        return 0
    if (res.get("c1") or {}).get("cache_unstable") or (res.get("c1") or {}).get("noisy"):
        return 0                                 # major faults or a loaded host in the measured window: no claim
    if not _quality_passed(quality_step or step, x, res, rules):
        return 0
    img = _rules_image(rules, doc, cfg.get("image"))
    if img is None:
        return 0
    key = model_key(x["gguf"])
    cur = rules.measured_best.get(key) or {}
    old = (cur.get("measured") or {}).get("tg_4k")
    noise = rules.fact("noise", 0.03)
    if isinstance(old, (int, float)) and not res["tg_4k"] > old * (1 + noise):
        return 0
    new_cfg = {k: copy.deepcopy(v) for k, v in cfg.items() if k not in MEASURED_BEST_VOLATILE}
    new_cfg.update(image=img, gguf=x["gguf"])
    src = step + (":" + run_tag if run_tag else "")
    pend = rules.data.setdefault("measured_best_pending", {}).setdefault(key, {})
    ent = pend.setdefault(config_id(new_cfg), {"config": new_cfg, "runs": []})
    if any(r["src"] == src for r in ent["runs"]):
        return 0                                 # idempotent per (step, run)
    ent["runs"].append({"src": src, "tg": round(res["tg"], 2), "tg_4k": round(res["tg_4k"], 2), "pp": round(res["pp"], 1)})
    ok = [r for r in ent["runs"] if not isinstance(old, (int, float)) or r["tg_4k"] > old * (1 + noise)]
    if len(ok) < 2:
        return 0                                 # one confirming run so far: wait for the second
    pair = ok[-2:]
    mean = lambda k: sum(r[k] for r in pair) / 2     # noqa: E731
    entry = {
        "config": new_cfg,
        "measured": {"tg": round(mean("tg"), 2), "tg_4k": round(mean("tg_4k"), 2), "pp": round(mean("pp"), 1),
                     "yardstick": MEASURED_BEST_YARDSTICK, "confirming_runs": 2},
        "src": step, "label": f"{img}/measured-best", "source": "learned",
        "note": f"two confirming runs {pair[0]['src']} + {pair[1]['src']} (@4K {pair[0]['tg_4k']}, {pair[1]['tg_4k']}): "
                f"beat {cur.get('src') or 'no entry'} @4K {old if old is not None else '-'}"}
    # speed alone does not promote (lead 16:49Z): the config also needs a passing G2 gate (tools/demo_quality.py);
    # until then the entry waits in measured_best_pending and `ae promote-pending` promotes it once G2 has passed
    q = qgate.g2_pass(new_cfg, (rules.images.get(img) or {}).get("ref", ""))
    if not q:
        ent["awaiting_g2"] = True
        ent["promote"] = entry
        return 0
    entry["quality_g2"] = q
    rules.set_measured_best(key, entry)
    rules.data["measured_best_pending"].pop(key, None)
    return 1


def promote_pending(rules: Rules, demoq_dir: str | None = None) -> list[str]:
    """Promote every pending measured best that waits only for G2 and now has a passing G2 row, if it still beats the
    stored best by more than the noise fact. Returns the promoted model keys (rules saved by the caller)."""
    out = []
    noise = rules.fact("noise", 0.03)
    for key, ents in list((rules.data.get("measured_best_pending") or {}).items()):
        for cid, ent in list(ents.items()):
            entry = ent.get("promote")
            if not ent.get("awaiting_g2") or not entry:
                continue
            img = entry["config"].get("image")
            q = qgate.g2_pass(entry["config"], (rules.images.get(img) or {}).get("ref", ""), demoq_dir)
            if not q:
                continue
            old = ((rules.measured_best.get(key) or {}).get("measured") or {}).get("tg_4k")
            if isinstance(old, (int, float)) and not entry["measured"]["tg_4k"] > old * (1 + noise):
                ents.pop(cid)                    # overtaken meanwhile: no longer an improvement
                continue
            entry = dict(entry, quality_g2=q)
            rules.set_measured_best(key, entry)
            rules.data["measured_best_pending"].pop(key, None)
            out.append(key)
            break
    return out


def _tier_key(gguf: str, image_ref: str, cfg: dict) -> str:
    return tier_key(gguf, image_ref, cfg)


def with_budget_args(args: list, budget: list[str]) -> list[str]:
    """extra_args with any --ssd-vram-budget(-pinned) pair replaced by `budget` (before --spec-draft-device, as in 025d)."""
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a in ("--ssd-vram-budget", "--ssd-vram-budget-pinned"):
            skip = True
            continue
        out.append(a)
    i = out.index("--spec-draft-device") if "--spec-draft-device" in out else len(out)
    return out[:i] + list(budget) + out[i:]


def _learn_tier_free(rules: Rules, step: str, x: dict, doc: dict) -> int:
    """b50-cache 11:09Z (cache@2bbc72c, +3.8 % decode): the SSD tier's VRAM budgets should be the free VRAM it sees at its
    first decode layer minus 1.5 GiB per card. Learn that free VRAM from the tier's `event=allocated ... devN_free_mib_before`
    line, per model / image / head-on-or-off (the MTP head and compute buffers change it)."""
    import glob
    import re as _re
    logs = glob.glob(os.path.join(step_dir(step), model_key(x["gguf"]), "server.log"))
    if not logs:
        return 0
    with open(logs[0], errors="replace") as f:
        txt = f.read()
    m0 = _re.search(r"event=allocated .*?dev0_free_mib_before=(\d+).*?dev1_free_mib_before=(\d+)", txt)
    if not m0:
        return 0
    ref = (doc.get("engines", {}).get(x["config"]["image"]) or {}).get("ref", x["config"]["image"])
    facts = rules.data.setdefault("facts", {})
    tbl = facts.setdefault("ssd_tier_free_mib", {"value": {}, "src": "learned from the tier's allocated log line"})
    tbl["value"][_tier_key(x["gguf"], ref, x["config"])] = {"dev0": int(m0.group(1)), "dev1": int(m0.group(2)), "src": step}
    return 1


def tier_budget_args(rules: Rules, gguf: str, image_ref: str, cfg: dict) -> list[str]:
    """ae.planner.tier_budget_args (both planners emit the budgets for planned ssd-tier variants), with the model's
    geometry for the 025e GPU0 compute-buffer margin."""
    m0 = load_profile(os.path.join(MODELS_ROOT, gguf)) if os.path.exists(os.path.join(MODELS_ROOT, gguf)) else None
    return _planner_tier_budget_args(rules, gguf, image_ref, cfg, m0.geometry if m0 is not None else None)


def learn(step: str) -> int:
    """Feed a step's successful measurements into rules.json as observations (efficiency priors learn from
    every engine step, not only from sealed tuning candidates). Idempotent per (step, model)."""
    from .ceilings import ceiling
    from .planner import placement, split_label
    from .rules import model_class
    d = step_dir(step)
    with open(os.path.join(d, "plan.json")) as f:
        doc = json.load(f)
    rules = Rules.load(os.path.join(AE, "rules.json"))
    hw = probe(os.path.join(AE, "state"))
    n = 0
    for x in doc["models"]:
        rp = os.path.join(d, model_key(x["gguf"]) + ".json")
        if not os.path.exists(rp):
            continue
        with open(rp) as f:
            res = json.load(f)
        cfg = x["config"]
        if res.get("compute_alloc_failed_mib"):
            m0 = load_profile(os.path.join(MODELS_ROOT, x["gguf"]))
            b = rules.data.setdefault("buffers", [])
            key = f"{step}:{model_key(x['gguf'])}"
            if not any(e.get("candidate_id") == key for e in b):
                b.append({"candidate_id": key, "geom": m0.geometry, "ubatch": cfg["ubatch"],
                          "compute_mib_max": res["compute_alloc_failed_mib"], "model": x["gguf"], "src": "alloc failure"})
                n += 1
        if res.get("error") or not res.get("tg"):
            continue
        n += learn_measured_best(rules, step, x, doc, res)
        if cfg.get("tiered_by"):
            n += _learn_tier_free(rules, step, x, doc)
        if cfg.get("tiered_by") or cfg.get("gpu0w_gpu1kv"):
            continue                    # SSD-sink / KV-split paths are their own engines; not llama.cpp priors
        if not os.path.exists(os.path.join(MODELS_ROOT, x["gguf"])):
            continue                    # model file deleted since (history row): nothing to profile
        m = load_profile(os.path.join(MODELS_ROOT, x["gguf"]))
        pl, _ = placement(m, hw, cfg, rules)
        cl = ceiling(m, hw, pl, ctx_fill=150, ubatch=cfg["ubatch"])
        o = {"source": "iteration", "candidate_id": f"{step}:{model_key(x['gguf'])}", "model": x["gguf"],
             "geom": m.geometry, "engine": cfg["engine"],
             "cls": model_class(m.is_moe, len(cfg["devices"]), bool(cfg.get("n_cpu_moe"))),
             "image": cfg["image"], "split": split_label(cfg), "spec": cfg.get("spec"),
             "measured": {"tg": res["tg"], "pp": res["pp"]},
             "ceiling": {"tg": round(cl.decode_tps, 3), "pp": round(cl.prefill_tps, 1)},
             "src": f"state/iterations/{step}"}
        before = len(rules.observations)
        rules.add_observation(o)
        n += len(rules.observations) - before
        if cfg.get("spec") and not (cfg.get("env") or {}).get("LLAMA_MTP_DRAFT_VOCAB"):
            # no with/without pair measured: the lever is measured(spec) / predicted(same config without spec)
            from .planner import predict
            base_cfg = dict(cfg, spec=None)
            pred = predict(m, hw, base_cfg, rules)
            if pred.get("tg"):
                rules.add_lever({"lever": "spec:" + cfg["spec"]["type"], "engine": cfg["engine"], "cls": o["cls"],
                                 "ratio_tg": round(res["tg"] / pred["tg"], 3),
                                 "candidate_ids": [o["candidate_id"], "predicted-no-spec"], "source": "iteration",
                                 "src": f"state/iterations/{step}: measured {res['tg']:.1f} / predicted {pred['tg']:.1f}"})
    rules.save()
    return n


def append_iterations(dj: dict) -> None:
    p = os.path.join(AE, "ITERATIONS.md")
    if not os.path.exists(p):
        with open(p, "w") as f:
            f.write("# Engine iterations (one line per step: change, before -> after, keep/revert)\n\n"
                    "| when | step | change | model | tg before -> after | pp before -> after | RAM peak GB | VRAM GiB | quality | verdict |\n"
                    "|---|---|---|---|---|---|---|---|---|---|\n")
    with open(p, "a") as f:
        for r in dj["rows"]:
            b = r.get("base") or {}
            q = r.get("quality") or {}
            f.write(f"| {dj['at']} | {dj['step']} | {dj['note']} ({dj['engine']}) | {r['slot']} | "
                    f"{_n(b.get('tg'))} -> {_n(r.get('tg'))}"
                    + (f" (@4K {_n(r['tg_4k'])}" + (f", load {r['load']:.0f}" if r.get('load') is not None else "") + ")"
                       if r.get('tg_4k') else "")
                    + f" | {_n(b.get('pp'))} -> {_n(r.get('pp'))} | "
                    f"{r.get('ram_peak_gb')} | {r.get('vram_gib')} | "
                    f"{'pass' if q.get('pass') else ('-' if not q else 'FAIL ' + '; '.join(q.get('reasons', [])))}"
                    f" smoke {r.get('smoke')} | {r['verdict']}{' (' + str(r['error'])[:60] + ')' if r.get('error') else ''} |\n")


def _n(v):
    return f"{v:.1f}" if isinstance(v, (int, float)) else "-"


# ---------- protocol C1 rule 4/5: ABAB interleave and the paired verdict ----------
ABAB_ORDER = "ABAB"
ABAB_GATE = 0.03
ABAB_METRIC = "tg_4k"


def _mean(xs):
    return sum(xs) / len(xs)


def abab_verdict(runs: list[dict], metric: str = ABAB_METRIC, gate_frac: float = ABAB_GATE) -> dict:
    """Paired verdict over runs in the order A1, B1, A2, B2 (plan C1 rule 5). `better` only if both B runs beat both
    A runs, both pairs (A1,B1) and (A2,B2) agree in sign, and the mean paired difference is above gate_frac on the
    gate metric; `worse` is the mirror image; everything else is `neutral`. Any errored/missing run is `invalid`,
    any cache-unstable run `cache-unstable` (no claim in either direction)."""
    out: dict = {"metric": metric, "gate": gate_frac}
    if len(runs) != 4:
        return dict(out, verdict="invalid", reason=f"{len(runs)} runs, need 4")
    for i, r in enumerate(runs):
        if r.get("error") or r.get("draft") or not isinstance(r.get(metric), (int, float)) or r[metric] <= 0:
            return dict(out, verdict="invalid", reason=f"run {ABAB_ORDER[i]}{i // 2 + 1} has no clean {metric}: "
                                                      f"{str(r.get('error') or 'missing')[:80]}")
    a, b = [runs[0][metric], runs[2][metric]], [runs[1][metric], runs[3][metric]]
    diffs = [(b[i] - a[i]) / a[i] for i in range(2)]
    out.update(a=a, b=b, pair_diffs=[round(d, 4) for d in diffs], mean_diff=round(_mean(diffs), 4),
               pairs_agree=(diffs[0] > 0) == (diffs[1] > 0))
    sec = {}
    for m in ("tg", "pp", "tg_4k"):
        if m != metric and all(isinstance(r.get(m), (int, float)) and r[m] > 0 for r in runs):
            sec[m] = round(_mean([(runs[i + 1][m] - runs[i][m]) / runs[i][m] for i in (0, 2)]), 4)
    out["secondary_mean_diff"] = sec
    out["regressions"] = [m for m, d in sec.items() if d < -gate_frac]
    out["load_max"] = [(r.get("c1") or {}).get("load_max_window") for r in runs]
    out["noise_cores"] = [(r.get("c1") or {}).get("noise_cores") for r in runs]
    if any((r.get("c1") or {}).get("cache_unstable") for r in runs):
        return dict(out, verdict="cache-unstable", reason="major faults in a measured window; rerun under C1")
    if any((r.get("c1") or {}).get("noisy") for r in runs):
        return dict(out, verdict="noisy", reason=f"other work above {c1mod.NOISY_CORES:g} cores on CPUs {c1mod.NOISE_CPUS} "
                                                  f"in a measured window (per run {out['noise_cores']}, load max "
                                                  f"{out['load_max']}); re-measure on a quiet host")
    if min(b) > max(a) and all(d > 0 for d in diffs) and out["mean_diff"] > gate_frac:
        return dict(out, verdict="better")
    if min(a) > max(b) and all(d < 0 for d in diffs) and out["mean_diff"] < -gate_frac:
        return dict(out, verdict="worse")
    return dict(out, verdict="neutral")


def abab_step_name(a: str, b: str) -> str:
    return f"abab-{a}-vs-{b}"[:90]


def _load_plan(step: str) -> dict:
    with open(os.path.join(step_dir(step), "plan.json")) as f:
        return json.load(f)


def plan_abab(a: str, b: str, step: str | None = None, metric: str = ABAB_METRIC,
              pre_a: str | None = None, pre_b: str | None = None) -> str:
    """Validate that steps A and B are planned and share at least one model; write the ABAB step's abab-plan.json.
    pre_a / pre_b: host shell run before every A / B run (C1 rule 7: cache drop / prewarm), output kept per run."""
    da, db = _load_plan(a), _load_plan(b)
    common = [x["slot"] for x in da["models"] if any(y["slot"] == x["slot"] and y["gguf"] == x["gguf"] for y in db["models"])]
    if not common:
        raise SystemExit(f"steps {a} and {b} share no model slot")
    step = step or abab_step_name(a, b)
    path = os.path.join(step_dir(step), "abab-plan.json")
    with open(path, "w") as f:
        json.dump({"step": step, "a": a, "b": b, "metric": metric, "slots": common, "created": time.time(),
                   "pre_a": pre_a or None, "pre_b": pre_b or None}, f, indent=1)
    return path


def run_pre(cmd: str | None, timeout_s: int = 900) -> dict | None:
    """The per-run pre-command (host shell); a failure is recorded, not fatal (the C1 record shows the cache state)."""
    if not cmd:
        return None
    import subprocess
    try:
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout_s)
        return {"cmd": cmd, "rc": r.returncode, "out": (r.stdout + r.stderr)[-4000:]}
    except subprocess.TimeoutExpired:
        return {"cmd": cmd, "rc": None, "out": f"timeout after {timeout_s} s"}


def run_abab(a: str, b: str, step: str | None = None, metric: str = ABAB_METRIC) -> dict:
    """Inside ONE evalq job: per model run A, B, A, B back to back (same images, flag flips only), with the C1 record of
    each run, then the paired verdict. Each run's result is saved as <model>.<A|B><n>.json, so a re-queued job resumes.
    ABAB runs are confirmation runs and are not charged to the 3-pass tuning cap (the two steps were)."""
    from . import runner
    step = step or abab_step_name(a, b)
    d = step_dir(step)
    da, db = _load_plan(a), _load_plan(b)
    rules = Rules.load(os.path.join(AE, "rules.json"))
    images = dict(rules.images)
    images.update(da["engines"])
    images.update(db["engines"])
    pp = os.path.join(d, "abab-plan.json")
    pre = {}
    if os.path.exists(pp):
        with open(pp) as f:
            ap = json.load(f)
        pre = {"A": ap.get("pre_a"), "B": ap.get("pre_b")}
    report = {"step": step, "a": a, "b": b, "metric": metric, "models": [], "pre": pre}
    for xa in da["models"]:
        xb = next((y for y in db["models"] if y["slot"] == xa["slot"] and y["gguf"] == xa["gguf"]), None)
        if xb is None:
            continue
        mk = model_key(xa["gguf"])
        runs = []
        skipped = None
        for i, lab in enumerate(ABAB_ORDER):
            n = i // 2 + 1
            tag = f"{lab}{n}"
            out = os.path.join(d, f"{mk}.{tag}.json")
            if os.path.exists(out):
                with open(out) as f:
                    runs.append(json.load(f))
                continue
            cfg = (xa if lab == "A" else xb)["config"]
            m = load_profile(os.path.join(MODELS_ROOT, xa["gguf"]))
            ok, why = runner.preflight(rules, float(cfg.get("planned_host_gb") or 0.0))
            if not ok:
                skipped = f"preflight before {tag}: {why}"
                runner.log(f"abab {step}: skip {mk}: {skipped}")
                break
            pre_out = run_pre(pre.get(lab))
            if pre_out is not None:
                runner.log(f"abab {step} {mk} pre {tag}: rc {pre_out['rc']} {pre_out['out'][-300:]}")
            runner.log(f"abab {step} {mk} run {tag} ({a if lab == 'A' else b})")
            os.makedirs(os.path.join(d, mk, tag), exist_ok=True)
            res = runner.run_server_candidate(cfg, images, os.path.join(d, mk, tag),
                                              tiered=bool(cfg.get("n_cpu_moe") or cfg.get("tiered_by")),
                                              predicted_tg=(xa if lab == "A" else xb).get("predicted_tg"),
                                              # AE_ABAB_G1=1: also the 4 x 512 greedy G1 text, for identity checks
                                              want_text=os.environ.get("AE_ABAB_G1") == "1")
            res["model_bytes"] = m.file_bytes
            res["abab_run"] = tag
            if pre_out is not None:
                res["pre_state"] = pre_out
            if any(k in str(res.get("error")) for k in ("before becoming healthy", "foreign server")):
                res["draft"] = True
            with open(out, "w") as f:
                json.dump(res, f, indent=1, default=str)
            runs.append(res)
        row = {"slot": xa["slot"], "model": mk}
        if skipped:
            row.update(verdict="invalid", reason=skipped)
        else:
            row.update(abab_verdict(runs, metric))
            row["runs"] = [{"tag": f"{ABAB_ORDER[i]}{i // 2 + 1}", "tg": r.get("tg"), "tg_4k": r.get("tg_4k"),
                            "pp": r.get("pp"), "smoke": (r.get("smoke") or {}).get("score"),
                            "load": (r.get("loadavg_start") or [None])[0], "c1": c1mod.summary_line(r.get("c1"))}
                           for i, r in enumerate(runs)]
            row["learned"] = learn_abab(rules, step, xb, db, row, runs)
        report["models"].append(row)
    rules.save()
    report["at"] = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())
    with open(os.path.join(d, "abab.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)
    return report


def learn_abab(rules: Rules, step: str, xb: dict, db: dict, row: dict, runs: list[dict]) -> int:
    """A `better` ABAB verdict supplies the two confirming runs for B (its two interleaved runs); anything else teaches
    nothing to measured_best. Quality is B's own step verdict (judged against the baseline there)."""
    if row.get("verdict") != "better":
        return 0
    return sum(learn_measured_best(rules, step, xb, db, runs[i], run_tag=f"B{i // 2 + 1}", quality_step=db.get("step"))
               for i in (1, 3))


def format_abab(report: dict) -> str:
    lines = [f"ABAB {report['a']} (A) vs {report['b']} (B), metric {report['metric']}"]
    for r in report["models"]:
        lines.append(f"  {r['model']}: {r['verdict'].upper()}"
                     + (f" ({r.get('reason')})" if r.get("reason") else "")
                     + (f" mean paired diff {r['mean_diff'] * 100:+.1f}% pairs {[round(x * 100, 1) for x in r['pair_diffs']]}"
                        f" A {r['a']} B {r['b']}" if "mean_diff" in r else ""))
        for u in r.get("runs", []):
            lines.append(f"    {u['tag']}: tg {_n(u['tg'])} @4K {_n(u['tg_4k'])} pp {_n(u['pp'])} smoke {u['smoke']} | {u['c1']}")
    return "\n".join(lines)
