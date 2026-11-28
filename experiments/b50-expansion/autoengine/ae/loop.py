"""Self-modifying loop: gate -> seal -> best -> rules update -> router entry.

ingest_model() is idempotent: it can be re-run offline on the store at any time.
"""
from __future__ import annotations

import json
import os
import time

from .ceilings import ceiling
from .launch import server_argv
from .model import load_profile
from .planner import LEVERS, config_class, placement, split_label
from .probe import probe
from .quality import gate
from .rules import Rules
from .store import Store, model_key

MODELS_ROOT = "/srv/noevia-models"
AE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def latency(res: dict, wl: dict) -> float:
    if not res.get("tg") or not res.get("pp"):
        return float("inf")
    return wl["prompt"] / res["pp"] + wl["gen"] / res["tg"]


def _lever_diff(a: dict, b: dict) -> list[str]:
    d = [k for k in LEVERS if a.get(k) != b.get(k) and k != "tensor_split"]
    if "spec" in d:                     # MTP's forced layout change (tiered) belongs to the spec lever
        d = [k for k in d if k != "n_cpu_moe"]
    return d


def ingest_model(root: str, gguf: str, ref_cid: str | None = None) -> dict:
    rules = Rules.load(os.path.join(root, "rules.json"))
    store = Store(os.path.join(root, "state"))
    hw = probe(os.path.join(root, "state"))
    m = load_profile(os.path.join(MODELS_ROOT, gguf))
    mkey = model_key(gguf)
    thr = rules.fact("quality_gate")
    wl = rules.fact("workload")
    base = os.path.join(root, "state", "candidates", mkey)
    cids = sorted(os.listdir(base)) if os.path.isdir(base) else []
    cands = {c: store.candidate(mkey, c) for c in cids}
    if ref_cid is None:
        ref_cid = next((c for c, d in cands.items() if d and d.get("role") == "reference"), None)
    ref_res = store.result(mkey, ref_cid) if ref_cid else None
    summary = {"model_key": mkey, "candidates": [], "workloads": {"agentic": wl, "chat": {"prompt": 512, "gen": 512}}}
    # ---- gate + seal
    for cid, cd in cands.items():
        res = store.result(mkey, cid)
        if res is None:
            continue
        sealed = os.path.exists(os.path.join(store.cdir(mkey, cid), "seal.json"))
        if not sealed:
            if res.get("error"):
                res["gate"] = {"pass": False, "checks": {}, "reasons": [res["error"]]}
                life = "failed"
            else:
                res["gate"] = gate(res, ref_res, thr, is_reference=(cid == ref_cid))
                sib = _no_spec_sibling(cd, cands, store, mkey)
                if (not res["gate"]["pass"] and cd["config"].get("spec") and not res.get("g2_has_probs")
                        and sib and res["gate"]["checks"].get("smoke", False)):
                    # draft decoding without logprobs: greedy verification must reproduce the sibling's text exactly
                    same = sum(1 for a, b in zip(res.get("g2_texts") or [], sib.get("g2_texts") or []) if a == b)
                    n = len(sib.get("g2_texts") or [])
                    res["mtp_text_identical_vs_sibling"] = f"{same}/{n}"
                    if n and same / n >= 0.9 and sib.get("g2_has_probs"):
                        res["gate"] = {"pass": True, "checks": {"smoke": True, "g2_by_sibling_text": True},
                                       "reasons": [f"no logprobs with drafting; text identical to no-draft sibling {same}/{n}"]}
                pred = (cd.get("predicted") or {}).get("tg")
                if pred and res.get("tg") and res["tg"] < 0.5 * pred:
                    res.setdefault("flags", []).append(f"decode {res['tg']:.1f} < half of predicted {pred:.1f}: "
                                                       "suspected VRAM spill or bad kernel path")
                life = "completed" if res["gate"]["pass"] else "rejected"
            store.write_result(mkey, cid, res)
            store.seal(mkey, cid, life)
        with open(os.path.join(store.cdir(mkey, cid), "seal.json")) as f:
            seal = json.load(f)
        summary["candidates"].append({"id": cid, "role": cd.get("role"), "label": cd.get("label"),
                                      "lifecycle": seal["lifecycle"], "tg": res.get("tg"), "pp": res.get("pp"),
                                      "latency_s": round(latency(res, wl), 2),
                                      "latency_chat_s": round(latency(res, {"prompt": 512, "gen": 512}), 2),
                                      "predicted": {k: (cd.get("predicted") or {}).get(k) for k in ("tg", "pp")},
                                      "gate": res.get("gate"), "g1": res.get("g1"), "g2": res.get("g2_vs_ref"),
                                      "smoke": (res.get("smoke") or {}).get("score"),
                                      "draft_acceptance": res.get("draft_acceptance"), "flags": res.get("flags"),
                                      "error": res.get("error")})
    # ---- best: lowest workload latency among gate-passing; a challenger must beat the reference by > noise
    ok = [c for c in summary["candidates"] if c["lifecycle"] == "completed"]
    best = None
    if ok:
        ref = next((c for c in ok if c["id"] == ref_cid), None)
        ch = min(ok, key=lambda c: c["latency_s"])
        noise = rules.fact("noise", 0.03)
        best = ch if (ref is None or ch["latency_s"] < ref["latency_s"] * (1 - noise)) else ref
        cfg = cands[best["id"]]["config"]
        store.set_best(mkey, {"id": best["id"], "gguf": gguf, "model_fp": m.fingerprint, "hw_fp": hw.fingerprint(),
                              "image": cfg["image"], "image_id": cands[best["id"]].get("image_id"),
                              "tg": best["tg"], "pp": best["pp"], "latency_s": best["latency_s"],
                              "label": best["label"], "at": time.time()})
        summary["best"] = best["id"]
        summary["best_chat"] = min(ok, key=lambda c: c["latency_chat_s"])["id"]
        summary["best_decode"] = max(ok, key=lambda c: c["tg"] or 0)["id"]
        summary["emitted"] = emit(root, mkey, cands[best["id"]], best, rules)
    # ---- rules: observations (speed is valid even when quality rejected) + levers + buffers
    for c in summary["candidates"]:
        if c["error"] or not c["tg"]:
            continue
        cfg = cands[c["id"]]["config"]
        pl, _ = placement(m, hw, cfg, rules)
        cl = ceiling(m, hw, pl, ctx_fill=150, ubatch=cfg["ubatch"])
        o = {"source": "sealed", "candidate_id": c["id"], "model": gguf, "geom": m.geometry, "engine": cfg["engine"],
             "cls": config_class(m, cfg),
             "image": cfg["image"], "split": split_label(cfg), "spec": cfg.get("spec"),
             "measured": {"tg": c["tg"], "pp": c["pp"]},
             "ceiling": {"tg": round(cl.decode_tps, 3), "pp": round(cl.prefill_tps, 1)},
             "gate": c["lifecycle"], "src": f"state/candidates/{mkey}/{c['id']}"}
        if o["split"] == "tensor":
            o["overhead_ms"] = round(m.n_layers * rules.fact("tensor_sync_ms_per_layer", 0.3), 2)
        rules.add_observation(o)
        bufs = (store.result(mkey, c["id"]).get("log") or {}).get("buffers_mib", {})
        comp = [v for k, v in bufs.items() if k.startswith("SYCL") and k.endswith(".compute")]
        if comp:
            b = rules.data.setdefault("buffers", [])
            if not any(x.get("candidate_id") == c["id"] for x in b):
                b.append({"candidate_id": c["id"], "ubatch": cfg["ubatch"], "compute_mib_max": max(comp),
                          "model": gguf})
    measured = [c for c in summary["candidates"] if not c["error"] and c["tg"]]
    for i, a in enumerate(measured):
        for b in measured[i + 1:]:
            ca, cb = cands[a["id"]]["config"], cands[b["id"]]["config"]
            d = _lever_diff(ca, cb)
            if len(d) != 1:
                continue
            lever = d[0]
            on, off = (a, b) if (ca.get(lever) and not cb.get(lever)) else (b, a)
            con = cands[on["id"]]["config"]
            name = {"spec": "spec:" + ((con.get("spec") or {}).get("type") or "none"),
                    "kv_type": "kv:" + str(con.get("kv_type"))}.get(lever, f"{lever}:{con.get(lever)}")
            rules.add_lever({"lever": name, "engine": con["engine"],
                             "cls": config_class(m, con),
                             "ratio_tg": round(on["tg"] / off["tg"], 3), "ratio_pp": round(on["pp"] / off["pp"], 3),
                             "candidate_ids": [on["id"], off["id"]], "source": "sealed",
                             "verdict": verdict(on, off, rules.fact("noise", 0.03), wl)})
    rules.save()
    summary["rules_observations"] = len(rules.observations)
    with open(os.path.join(root, "state", "candidates", mkey, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    return summary


def _no_spec_sibling(cd: dict, cands: dict, store, mkey: str) -> dict | None:
    cfg = cd["config"]
    for cid, other in cands.items():
        oc = (other or {}).get("config") or {}
        if oc and not oc.get("spec") and set(_lever_diff(cfg, oc)) == {"spec"}:
            return store.result(mkey, cid)
    return None


def verdict(on: dict, off: dict, noise: float, wl: dict) -> str:
    """crit ablation verdict for a lever: pays / slows / trades / neutral / breaks."""
    if on["lifecycle"] == "rejected" and off["lifecycle"] != "rejected":
        return "breaks"
    rtg, rpp = on["tg"] / off["tg"], on["pp"] / off["pp"]
    up = rtg > 1 + noise or rpp > 1 + noise
    down = rtg < 1 - noise or rpp < 1 - noise
    if up and down:
        return "trades"
    return "pays" if up else "slows" if down else "neutral"


def router_name(rules: Rules, gguf: str) -> str:
    ht = rules.data.get("hand_tuned", {}).get(gguf, {})
    return ht.get("router_name") or model_key(gguf).rsplit("-", 1)[0].lower()


def emit(root: str, mkey: str, cand: dict, best: dict, rules: Rules) -> dict:
    """Write out/configs/<mkey>.json (launch config) and out/router/<mkey>.toml ([[models]] entry)."""
    from . import ssd_index
    cfg = ssd_index.resolve(cand["config"], cand["config"]["gguf"], root)    # planned ssd-tier: alias TSV + mount
    name = router_name(rules, cfg["gguf"]) + "-auto"
    os.makedirs(os.path.join(root, "out", "configs"), exist_ok=True)
    os.makedirs(os.path.join(root, "out", "router"), exist_ok=True)
    cpath = os.path.join(root, "out", "configs", f"{mkey}.json")
    images = {cfg["image"]: rules.images[cfg["image"]]}
    with open(cpath, "w") as f:
        json.dump({"config": cfg, "images": images, "alias": name, "candidate_id": best["id"],
                   "measured": {"tg": best["tg"], "pp": best["pp"]}, "gate": best["gate"]}, f, indent=1)
    devs = "+".join({0: "renderD128", 1: "renderD129"}[d] for d in cfg["devices"])
    tiered = bool(cfg.get("n_cpu_moe") or cfg.get("tiered_by"))
    launch = f"{AE}/bin/ae-launch"
    if cfg["engine"].startswith("strata"):
        from . import strata_path
        tk = os.path.join(root, "state", "packs", mkey, "tokenizer")
        conf = strata_path.server_config(cfg, tk, os.path.join(root, "logs", f"{mkey}.engine.log"), "nrouter-strata", name)
        spath = strata_path.write_config(os.path.join(root, "out", "configs", f"{mkey}.strata.json"), conf)
        argv = " ".join(strata_path.server_argv(spath, 18191))
        toml = f"""# autoengine sealed candidate {best['id']} ({best['label']}), {time.strftime('%Y-%m-%d', time.gmtime())}
# measured decode {best['tg']:.1f} t/s, prefill {best['pp']:.0f} t/s; quality gate: pass; engine flags: {conf['env']['AE_STRATA_ARGS']}
[[models]]
name = "{name}"
engine = "strata"
devices = "{devs}"
notes = "autoengine {best['id']}: {best['label']}; {best['tg']:.1f} tg / {best['pp']:.0f} pp; gate pass"
cmd = "exec {argv}"
proxy = "http://127.0.0.1:18191"
health = "/health"
health_expect = '"loaded": true'
ready_timeout = 900
containers = ["nrouter-strata"]
"""
        tpath = os.path.join(root, "out", "router", f"{mkey}.toml")
        with open(tpath, "w") as f:
            f.write(toml)
        return {"config": spath, "router_entry": tpath, "name": name}
    toml = f"""# autoengine sealed candidate {best['id']} ({best['label']}), {time.strftime('%Y-%m-%d', time.gmtime())}
# measured decode {best['tg']:.1f} t/s, prefill {best['pp']:.0f} t/s; quality gate: pass
# exact command: {' '.join(server_argv(cfg, rules.images, 'nrouter-llama', 18190, name))}
[[models]]
name = "{name}"
engine = "llamacpp"
devices = "{devs}"
notes = "autoengine {best['id']}: {best['label']}; {best['tg']:.1f} tg / {best['pp']:.0f} pp; gate pass"
cmd = "exec {launch} {cpath} --port 18190 --name nrouter-llama"
proxy = "http://127.0.0.1:18190"
health = "/health"
health_expect = '"ok"'
ready_timeout = {1200 if tiered else 600}
stop = "docker stop -t 20 nrouter-llama"
containers = ["nrouter-llama"]
"""
    tpath = os.path.join(root, "out", "router", f"{mkey}.toml")
    with open(tpath, "w") as f:
        f.write(toml)
    return {"config": cpath, "router_entry": tpath, "name": name}
