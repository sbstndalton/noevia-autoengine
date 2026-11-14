"""Planner: engine + placement for a GGUF on this hardware, from measured rules, then <= 3 candidates.

Pipeline:  profile + hardware + rules -> enumerate feasible variants (engine x image x placement x
spec x kv) -> fit check per card -> predicted t/s = ceiling x learned efficiency (+ fixed sync
overheads) x lever gains -> rank by workload latency -> pick reference + best + one ablation.
"""
from __future__ import annotations

import copy
import os
import hashlib
import json
from dataclasses import dataclass, field

from .ceilings import Placement, ceiling
from .model import ModelProfile, GiB
from .probe import Hardware
from .rules import Rules, model_class

MODELS_ROOT = "/srv/noevia-models"
KV_BYTES = {"f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32, "f32": 4.0}
# SSD expert tier (our llama.cpp build with the ported InferSSD sink, ITERATIONS 020a/025c/025d): every routed expert
# lives on the host (RAM page cache + NVMe) and the tier caches hot experts in the VRAM left after the dense weights.
SSD_SINK = "inferssd-sink"
SSD_ALIAS_TSV = "{ssd_alias_tsv}"         # resolved by ae/ssd_index.resolve (builds the alias TSV, mounts it)
SSD_CLASS = "moe-ssd-tiered"


def is_ssd_tier(cfg: dict) -> bool:
    return cfg.get("tiered_by") == SSD_SINK


def config_class(m: ModelProfile, cfg: dict, kv_ram: bool = False) -> str:
    """Observation / lever class of a config: the SSD tier is its own memory regime (moe-ssd-tiered)."""
    if is_ssd_tier(cfg):
        return SSD_CLASS
    return model_class(m.is_moe, len(cfg["devices"]), bool(cfg.get("n_cpu_moe")) or kv_ram)


def draft_device(cfg: dict, n: int) -> int:
    """Index of the card holding the draft head: `--spec-draft-device SYCLk` in extra_args, else the last card."""
    args = [str(x) for x in cfg.get("extra_args") or []]
    for i, a in enumerate(args[:-1]):
        d = args[i + 1]
        if a == "--spec-draft-device" and d.startswith("SYCL") and d[4:].isdigit() and int(d[4:]) < n:
            return int(d[4:])
    return n - 1


def model_key(gguf_rel: str) -> str:
    from .store import model_key as mk     # ae.store imports this module
    return mk(gguf_rel)


def tier_key(gguf: str, image_ref: str, cfg: dict) -> str:
    return f"{model_key(gguf)}|{image_ref}|{'head' if cfg.get('spec') else 'nohead'}"


def tier_budget_args(rules: Rules, gguf: str, image_ref: str, cfg: dict, geom: str | None = None) -> list[str]:
    """--ssd-vram-budget / --ssd-vram-budget-pinned = learned free VRAM - margin (default 1.5 GiB per card); empty if not
    learned yet (the tier's own default budget then applies on the first run, which teaches it). b50-cache 11:09Z."""
    tbl = (rules.fact("ssd_tier_free_mib", {}) or {})
    f = tbl.get(tier_key(gguf, image_ref, cfg))
    if not f:
        return []
    margin = int(rules.fact("ssd_tier_margin_mib", 1536))
    # 025e: with the MTP head on GPU0, a 2211 MiB compute buffer failed to allocate next to a free-1.5 GiB tier, so
    # GPU0 keeps at least the largest compute buffer learned for this model + 512 MiB
    learned = [b.get("compute_mib_max", 0) for b in rules.data.get("buffers", [])
               if geom is not None and b.get("geom") == geom]
    margin0 = max(margin, int(max(learned, default=0)) + 512)
    b0, b1 = max(0, f["dev0"] - margin0), max(0, f["dev1"] - margin)
    return ["--ssd-vram-budget", str(b0 * 2**20), "--ssd-vram-budget-pinned", str(b1 * 2**20)]


# ------------------------------------------------------------------ config

def config_id(cfg: dict) -> str:
    c = {k: v for k, v in cfg.items() if k not in ("label", "why", "predicted")}
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]


def base_config(m: ModelProfile, gguf_rel: str, ctx: int, rules: Rules) -> dict:
    """env starts with AE_LOAD_HYGIENE=1 (council r2 item 2): no MAP_POPULATE of the whole file, and file pages dropped
    after each tensor is copied out of the mapping (GPU uploads, CPU_REPACK experts)."""
    return {
        "engine": "llamacpp", "image": rules.fact("baseline_image", "prod"), "gguf": gguf_rel,
        "devices": [0], "split_mode": "none", "tensor_split": None, "n_cpu_moe": 0,
        "ctx": ctx, "ubatch": 1024, "batch": 2048, "fa": True, "kv_type": "f16", "kv_offload": True,
        "spec": None, "threads": None, "no_warmup": False, "mem_limit_gb": None,
        "env": {"AE_LOAD_HYGIENE": "1"},
    }


# ------------------------------------------------------------------ placement / fit

@dataclass
class Fit:
    ok: bool
    per_gpu: list = field(default_factory=list)      # dicts: weights, experts, kv, compute, total, usable
    cpu_expert_bytes: int = 0
    ram_budget: int = 0
    nvme_bytes: int = 0
    reasons: list = field(default_factory=list)
    host_cache_bytes: int = 0                        # prompt cache + context checkpoints (anonymous host memory)


def compute_buffer_bytes(rules: Rules, ubatch: int, is_moe: bool, geom: str | None = None) -> int:
    bufs = rules.data.get("buffers", [])
    own = [b["compute_mib_max"] * ubatch / b["ubatch"] for b in bufs if geom and b.get("geom") == geom and b.get("ubatch")]
    if own:                                    # this model's own measured compute buffer, scaled to the ubatch
        return int(max(own) * 1.1 * (1 << 20))
    seen = [b["compute_mib_max"] for b in bufs if b.get("ubatch") == ubatch and not b.get("geom")]
    if seen:                                   # learned from parsed server logs of sealed candidates
        return int(max(seen) * 1.1 * (1 << 20))
    base = rules.fact("compute_buffer_base_gib", 0.35)
    per = rules.fact("compute_buffer_gib_per_1024_ubatch", 0.35)
    return int((base + per * ubatch / 1024) * GiB)


def usable_vram(rules: Rules, hw: Hardware, i: int, tiered: bool = False) -> int:
    usable = rules.fact("vram_usable_gib", 15.92) * GiB
    usable = min(usable, hw.gpus[i].vram_bytes)
    margin = rules.fact("tiered_vram_margin_gib", 1.5) if tiered else rules.fact("vram_margin_gib", 0.5)
    return int(usable - margin * GiB)


def ram_budget(rules: Rules, hw: Hardware) -> int:
    """Stable RAM-tier budget for planning: total - production reserve - always-resident services, capped. The
    momentary MemAvailable (other jobs) is checked by the runner right before a launch, not baked into plans."""
    reserve = rules.fact("ram_reserve_gb", 18) * 1e9
    resident = rules.fact("resident_services_gb", 13) * 1e9
    cap = rules.fact("ram_tier_cap_gb", 31) * 1e9
    return int(max(0, min(cap, hw.ram_total - reserve - resident)))


MIB = 1 << 20
CKPT_HEADER_BYTES = 1024          # state headers of one checkpoint (cell meta + per-layer type/row size), rounded up


def _arg(cfg: dict, *names: str):
    """Value of an explicit server flag in extra_args (the SSD tier's `--cache-ram 0`), else None."""
    a = [str(x) for x in cfg.get("extra_args") or []]
    for i, x in enumerate(a[:-1]):
        if x in names:
            return a[i + 1]
    return None


def checkpoint_bytes(m: ModelProfile, cfg: dict) -> int:
    """One context checkpoint = the target's recurrent state (attention KV is not in a partial state) + the draft's
    partial state + the speculative state. An MTP head's speculative state is one n_embd_out f32 row; an attached MTP
    GGUF runs with n_rs_seq 0, so its own partial state is empty (fit-off.r1 server.log: 0.00 MiB). Flash-Next IQ3_XXS
    + MTP: 112.570 + 0.039 + 0.001 = 112.610 MiB, the logged size."""
    if not m.recurrent_state_bytes:
        return 0
    sp = cfg.get("spec") or {}
    return m.recurrent_state_bytes + CKPT_HEADER_BYTES + (4 * m.n_embd_out if sp.get("type") == "draft-mtp" else 0)


def host_cache(m: ModelProfile, hw: Hardware, cfg: dict, rules: Rules, cpu_exp: int) -> dict:
    """Planner-owned host RAM for llama-server's own caches (council r4 item 4), counted in the RAM budget:
    --ctx-checkpoints N = clamp(ckpt_ram_gb / checkpoint size, ckpt_min, ckpt_max) on recurrent models (llama.cpp
    keeps 32 per slot, 2.6-5.4 GB nobody budgets); --cache-ram = what the RAM budget leaves after the CPU experts and
    the checkpoints, between cache_ram_min_mib and cache_ram_max_mib (a model fully in VRAM gets the maximum, a model
    whose RAM is its expert cache gets the minimum). Explicit flags in extra_args win. Only anonymous memory is counted:
    with AE_LOAD_HYGIENE=1 (base_config, r2 item 2) the GPU weights' file pages are dropped after the upload, and file
    pages are reclaimable anyway."""
    if cfg.get("engine", "llamacpp") != "llamacpp":
        return {"cache_ram_mib": None, "ctx_checkpoints": None, "ckpt_bytes": 0, "bytes": 0}
    ck = checkpoint_bytes(m, cfg)
    n = cfg.get("ctx_checkpoints")
    x = _arg(cfg, "--ctx-checkpoints", "-ctxcp", "--swa-checkpoints")
    if x is not None:
        n = int(x)
    elif n is None and ck:
        n = int(min(rules.fact("ckpt_max", 8), max(rules.fact("ckpt_min", 2), rules.fact("ckpt_ram_gb", 0.75) * 1e9 // ck)))
    ckpt = (n or 0) * ck
    mib = cfg.get("cache_ram_mib")
    x = _arg(cfg, "--cache-ram", "-cram")
    if x is not None:
        mib = int(x)
    elif mib is None:
        free = ram_budget(rules, hw) - cpu_exp - ckpt
        lo, hi = int(rules.fact("cache_ram_min_mib", 2048)), int(rules.fact("cache_ram_max_mib", 12288))
        mib = int(min(hi, max(lo, free // MIB // 256 * 256)))
    return {"cache_ram_mib": mib, "ctx_checkpoints": n, "ckpt_bytes": ck, "bytes": max(mib, 0) * MIB + ckpt}


def with_host_cache(m: ModelProfile, hw: Hardware, cfg: dict, rules: Rules) -> dict:
    """cfg with cache_ram_mib / ctx_checkpoints set from the plan (llamacpp only; already set or explicit values kept)."""
    if cfg.get("engine", "llamacpp") != "llamacpp":
        return cfg
    pl, _ = placement(m, hw, cfg, rules)
    h = host_cache(m, hw, cfg, rules, pl.cpu_expert_bytes + pl.nvme_expert_bytes)
    out = dict(cfg, cache_ram_mib=h["cache_ram_mib"])
    if h["ctx_checkpoints"] is not None:
        out["ctx_checkpoints"] = h["ctx_checkpoints"]
    return out


def layer_device(i: int, n_layers: int, ts: list | None, n_dev: int) -> int:
    """llama.cpp -sm layer: block i goes to the first device whose cumulative split share reaches
    i/(n_layers+1) (the output layer is unit n_layers). The boundary is inclusive: calibrated on
    bigmodel/runs/orn-p2.server.log, where -ts 36,13 put blocks 0-36 on SYCL0 (12392 MiB) and 37-47 +
    output on SYCL1 (14294 MiB), exactly what this function reproduces."""
    if n_dev == 1:
        return 0
    ts = ts or [1] * n_dev
    tot = sum(ts)
    cum = 0.0
    x = i / (n_layers + 1)
    for d, w in enumerate(ts):
        cum += w / tot
        if x <= cum + 1e-9:
            return d
    return n_dev - 1


def ts_for_blocks(n0: int, n_layers: int) -> list[int]:
    """-ts that puts exactly blocks [0, n0) on GPU0 and the rest + output on GPU1. The ratio sits half a
    block between boundaries, so float rounding in llama.cpp cannot move a block across."""
    return [2 * n0 - 1, 2 * (n_layers + 1) - (2 * n0 - 1)]


def placement(m: ModelProfile, hw: Hardware, cfg: dict, rules: Rules) -> tuple[Placement, Fit]:
    devs = cfg["devices"]
    n = len(devs)
    L = m.n_layers
    mode = cfg["split_mode"] if n > 1 else "none"
    ts = cfg.get("tensor_split")
    kvb = KV_BYTES.get(cfg.get("kv_type", "f16"), 2.0)
    w = [0] * n
    ew = [0] * n
    kv = [0] * n
    cpu_exp = 0
    ssd = is_ssd_tier(cfg)
    for i in range(L):
        lb = m.layer_bytes.get(i, 0)
        eb = m.expert_bytes_per_layer.get(i, 0)
        on_cpu = ssd or i < cfg.get("n_cpu_moe", 0)      # the SSD sink owns every routed expert
        if on_cpu:
            cpu_exp += eb
            lb -= eb
            eb = 0
        layer_kv = 0
        if i in m.kv_elems_per_layer:
            elems, swa = m.kv_elems_per_layer[i]
            toks = min(cfg["ctx"], m.swa_window) if swa and m.swa_window else cfg["ctx"]
            layer_kv = int(elems * kvb * toks)
        if mode == "tensor":
            share = [x / sum(ts) for x in ts] if ts else [1 / n] * n
            for d in range(n):
                w[d] += int(lb * share[d]); ew[d] += int(eb * share[d]); kv[d] += int(layer_kv * share[d])
        else:
            d = layer_device(i, L, ts, n)
            w[d] += lb; ew[d] += eb; kv[d] += layer_kv
    out = m.bytes_by_class.get("embed", 0) if m.tied_output else m.bytes_by_class.get("output", 0)
    unread = [0] * n
    if mode == "tensor":
        for d in range(n):
            w[d] += out // n
    else:
        w[n - 1] += out
    sp = cfg.get("spec") or {}
    dd = draft_device(cfg, n)
    if sp.get("type") == "draft-mtp" and not sp.get("model"):
        # the MTP block lives with the head; its per-token cost is inside the measured lever ratio
        mtp = m.bytes_by_class.get("mtp", 0)
        w[dd] += mtp
        unread[dd] += mtp
    elif sp.get("bytes"):
        w[dd] += int(sp["bytes"])             # external drafter (MTP / EAGLE3 / DSpark file) resident with the head
        unread[dd] += int(sp["bytes"])
    if cfg.get("gpu0w_gpu1kv") and n == 2:
        # owner 17:05Z: every weight on GPU0 (fast link), KV and buffers on GPU1 (-sm layer -ts 0,1 -ot ...=SYCL0)
        w, ew, kv = [sum(w), 0], [sum(ew), 0], [0, sum(kv)]
    kv_tier = "gpu" if cfg.get("kv_offload", True) else "ram"
    if kv_tier == "ram":
        kv = [0] * n
    pl = Placement(gpu_bytes=w, gpu_expert_bytes=ew, cpu_expert_bytes=cpu_exp, kv_tier=kv_tier,
                   kv_bytes=sum(kv), parallel=(mode == "tensor"), gpu_unread_bytes=unread)
    hc = host_cache(m, hw, cfg, rules, cpu_exp)
    fit = Fit(ok=True, cpu_expert_bytes=cpu_exp, ram_budget=max(0, ram_budget(rules, hw) - hc["bytes"]),
              host_cache_bytes=hc["bytes"])
    cb = compute_buffer_bytes(rules, cfg["ubatch"], m.is_moe, m.geometry)
    for d in range(n):
        gi = devs[d]
        tot = w[d] + kv[d] + (cb if not (cfg.get("gpu0w_gpu1kv") and d == 0) else 0)
        u = usable_vram(rules, hw, gi, tiered=bool(cfg.get("n_cpu_moe")) or ssd)
        fit.per_gpu.append({"gpu": gi, "weights": w[d], "experts": ew[d], "kv": kv[d], "compute": cb,
                            "total": tot, "usable": u})
        if tot > u:
            fit.ok = False
            fit.reasons.append(f"gpu{gi} needs {tot / GiB:.2f} GiB > usable {u / GiB:.2f} GiB")
    if cpu_exp > fit.ram_budget:
        fit.nvme_bytes = cpu_exp - fit.ram_budget
        pl.nvme_expert_bytes = fit.nvme_bytes
        pl.cpu_expert_bytes = fit.ram_budget
        fit.reasons.append(f"CPU experts {cpu_exp / 1e9:.1f} GB exceed RAM budget {fit.ram_budget / 1e9:.1f} GB:"
                           f" {fit.nvme_bytes / 1e9:.1f} GB stream from NVMe")
    return pl, fit


# ------------------------------------------------------------------ prediction

def split_label(cfg: dict) -> str:
    if len(cfg["devices"]) == 1:
        return "none"
    return cfg["split_mode"]


def predict(m: ModelProfile, hw: Hardware, cfg: dict, rules: Rules) -> dict:
    pl, fit = placement(m, hw, cfg, rules)
    if cfg["engine"].startswith("strata"):
        from . import strata_path
        sf = strata_path.fit(m, cfg["layer_split"], cfg["ctx"], rules.fact("vram_usable_gib", 15.66),
                             rules.fact("vram_margin_gib", 0.4))
        fit.ok = sf["ok"]
        fit.reasons = [] if sf["ok"] else [f"strata footprint {sf['gpu_gib']} GiB > {sf['limit_gib']}"]
        for g, gib in zip(fit.per_gpu, sf["gpu_gib"]):
            g["total"] = int(gib * GiB)
    cls = config_class(m, cfg, pl.kv_tier == "ram")
    ctx_fill = rules.fact("workload_ctx_fill", 4096)
    c = ceiling(m, hw, pl, ctx_fill=ctx_fill, ubatch=cfg["ubatch"],
                kv_bytes_per_elem=KV_BYTES.get(cfg["kv_type"], 2.0))
    split = split_label(cfg)
    eng = cfg["engine"]
    eff_tg, basis_tg = rules.efficiency("tg", cls, eng, cfg["image"], split, m.geometry)
    eff_pp, basis_pp = rules.efficiency("pp", cls, eng, cfg["image"], split, m.geometry)
    overhead_ms = 0.0
    if split == "tensor":
        overhead_ms = m.n_layers * rules.fact("tensor_sync_ms_per_layer", 0.3)
    t_tok = (1e3 / c.decode_tps) / eff_tg + overhead_ms if c.decode_tps else float("inf")
    tg = 1e3 / t_tok
    pp = c.prefill_tps * eff_pp
    gains = {}
    if cfg.get("spec"):
        lever = "spec:" + cfg["spec"]["type"]
        g_tg, n_tg = rules.lever_gain(lever, cls, eng, "tg")
        g_pp, _ = rules.lever_gain(lever, cls, eng, "pp")
        tg *= g_tg
        pp *= g_pp
        gains[lever] = {"tg": g_tg, "pp": g_pp, "n": n_tg}
    if (cfg.get("env") or {}).get("LLAMA_MTP_DRAFT_VOCAB") and cfg.get("spec"):
        g, _ = rules.lever_gain("feat:mtp_trim", cls, eng, "tg")
        if g == 1.0:
            g = rules.fact("mtp_trim_gain", 1.163)
        tg *= g
        gains["feat:mtp_trim"] = {"tg": g}
    if cfg.get("kv_type") not in ("f16", "bf16"):
        g, _ = rules.lever_gain("kv:" + cfg["kv_type"], cls, eng, "tg")
        tg *= g
        gains["kv:" + cfg["kv_type"]] = {"tg": g}
    wl = rules.fact("workload", {"prompt": 4096, "gen": 512})
    latency = wl["prompt"] / max(pp, 1e-9) + wl["gen"] / max(tg, 1e-9)
    return {"cls": cls, "split": split, "fit": fit.ok, "fit_reasons": fit.reasons,
            "per_gpu_gib": [round(g["total"] / GiB, 2) for g in fit.per_gpu],
            "cpu_expert_gb": round(fit.cpu_expert_bytes / 1e9, 2), "nvme_gb": round(fit.nvme_bytes / 1e9, 2),
            "ceiling": {"tg": round(c.decode_tps, 2), "pp": round(c.prefill_tps, 1), "bound": c.bound,
                        "ms": {k: round(v, 3) for k, v in c.decode_ms_by_tier.items()}},
            "eff": {"tg": round(eff_tg, 3), "tg_basis": basis_tg, "pp": round(eff_pp, 3), "pp_basis": basis_pp},
            "overhead_ms": round(overhead_ms, 2), "gains": gains,
            "tg": round(tg, 2), "pp": round(pp, 1), "latency_s": round(latency, 2)}


# ------------------------------------------------------------------ variant enumeration

def _tiered_layout(m: ModelProfile, hw: Hardware, cfg: dict, rules: Rules) -> dict | None:
    """Both cards, layer split. The slow-PCIe card (GPU1) takes the LAST blocks fully resident (it
    must not read host memory per token); GPU0 takes the rest with as many expert layers as fit;
    experts of the first n_cpu_moe blocks live in RAM. Returns cfg or None."""
    L = m.n_layers
    c = copy.deepcopy(cfg)
    c.update(devices=[0, 1], split_mode="layer")
    best = None
    for n0 in range(L - 1, 0, -1):           # GPU0 = blocks [0, n0), GPU1 = blocks [n0, L) + output
        c["tensor_split"] = ts_for_blocks(n0, L)
        c["n_cpu_moe"] = n0                   # worst case for GPU0: all its experts on the CPU
        _, fit = placement(m, hw, c, rules)
        if fit.per_gpu[1]["total"] > fit.per_gpu[1]["usable"]:
            break
        if fit.per_gpu[0]["total"] <= fit.per_gpu[0]["usable"]:
            best = n0
        else:
            break
    if best is None:
        return None
    n0 = best
    c["tensor_split"] = ts_for_blocks(n0, L)
    # now pull expert layers onto GPU0 from the top of its range while it fits
    ncm = n0
    while ncm > 0:
        c["n_cpu_moe"] = ncm - 1
        _, fit = placement(m, hw, c, rules)
        if fit.per_gpu[0]["total"] > fit.per_gpu[0]["usable"]:
            break
        ncm -= 1
    c["n_cpu_moe"] = ncm
    if ncm == 0:
        return None          # fits without tiering; the VRAM paths cover it
    return c


def _balanced_split(m: ModelProfile, hw: Hardware, cfg: dict, rules: Rules, mode: str) -> dict | None:
    """Two cards, everything in VRAM. -ts biased to GPU0 (fast PCIe, holds the hot path): give GPU0 the
    largest share that still leaves GPU1 headroom ratio >= GPU0's (bias factor from rules)."""
    L = m.n_layers
    c = copy.deepcopy(cfg)
    c.update(devices=[0, 1], split_mode=mode)
    bias = rules.fact("ts_bias_gpu0", 0.55)
    if mode == "tensor":
        # tensor split reads both shares in parallel: the larger share bounds the token, so stay even
        # unless memory forces a skew (bias applies to layer split only)
        for s0 in (50, 55, 60):
            c["tensor_split"] = [s0, 100 - s0] if s0 != 50 else None
            if placement(m, hw, c, rules)[1].ok:
                return c
        return None
    best = None
    for n0 in range(L, 0, -1):
        c["tensor_split"] = ts_for_blocks(n0, L)
        _, fit = placement(m, hw, c, rules)
        if fit.ok:
            share = n0 / (L + 1)
            if best is None or abs(share - bias) < abs(best / (L + 1) - bias):
                best = n0
    if best is None:
        return None
    c["tensor_split"] = ts_for_blocks(best, L)
    return c


def discover_drafts(m: ModelProfile, gguf_rel: str, rules: Rules) -> list[dict]:
    """Draft heads for speculative decoding (owner 03:20Z / 18:45Z: on by default where available, quality-gated):
    the model's own MTP/NextN layers, a sibling MTP / EAGLE3 / DFlash / DSpark drafter GGUF next to the model (or in a
    candidates/<name>-eagle3 style folder), and n-gram lookup for code models."""
    import glob
    import re as _re
    out = []
    if m.has_mtp:
        out.append({"type": "draft-mtp", "n_max": rules.fact("mtp_draft_n", 3)})
    d = os.path.dirname(os.path.join(MODELS_ROOT, gguf_rel))
    base = _re.sub(r"(-UD)?-(I?Q\d|Q\d|BF16|F16).*$", "", os.path.basename(gguf_rel), flags=_re.I).lower()
    cands = (glob.glob(os.path.join(d, "*.gguf")) + glob.glob(os.path.join(d, "*", "*.gguf"))
             + glob.glob(os.path.join(MODELS_ROOT, "candidates", "*", "*.gguf"))
             + glob.glob(os.path.join(MODELS_ROOT, "candidates", "*", "*", "*.gguf"))
             + glob.glob(os.path.join(MODELS_ROOT, "candidates", "*", "*", "*", "*.gguf")))
    for f in sorted(set(cands)):
        n = os.path.basename(f).lower()
        if os.path.abspath(f) == os.path.abspath(os.path.join(MODELS_ROOT, gguf_rel)):
            continue
        same_dir = os.path.dirname(f) == d
        kind = ("draft-mtp" if n.startswith("mtp-") else "draft-eagle3" if "eagle3" in n
                else "draft-dflash" if "dflash" in n else "draft-dspark" if "dspark" in n else None)
        if not kind:
            continue
        stem = _re.sub(r"^(mtp-)|(\.eagle3.*|-speculator.*|-dflash.*|-dspark.*|\.gguf)$", "", n)
        norm = lambda t: _re.sub(r"[_.\s]+", "-", t)
        key_b, key_n, key_s = norm(base)[:11], norm(n), norm(stem)[:11]
        if same_dir or (key_b and key_b in key_n) or (key_s and key_s in norm(base)):
            # newmodels/DRAFTS.md (b50-sonnet, measured): an attached MTP head pays most at n=2 (Gemma4-26B +19 %,
            # n=6 only +12 %)
            out.append({"type": kind, "model": os.path.relpath(f, MODELS_ROOT),
                        # DFlash emits a whole block per draft pass (docs/speculative.md: n-max 15, clamped to the trained block)
                        "n_max": (rules.fact("mtp_attached_draft_n", 2) if kind == "draft-mtp"
                                  else rules.fact("dflash_draft_n", 15) if kind == "draft-dflash"
                                  else 6),
                        "bytes": os.path.getsize(f)})
    if not out and _re.search(r"coder|code", gguf_rel, _re.I):
        # DRAFTS.md: n-gram lookup on Qwen3-Coder-Next +10-18 % decode, greedy identical, m insensitive (8 best)
        out.append({"type": "ngram-simple", "size_m": rules.fact("ngram_size_m", 8)})
    seen, uniq = set(), []
    for x in out:
        k = (x["type"], x.get("model"))
        if k not in seen:
            seen.add(k)
            uniq.append(x)
    return uniq


def ssd_only_image(info: dict) -> bool:
    """An SSD-tier image that only serves the ssd-tier layout (it is not the default build yet: goal 3)."""
    return bool((info.get("features") or {}).get("ssd_tier") and info.get("ssd_tier_only"))


def _ssd_tier_variants(m: ModelProfile, hw: Hardware, base: dict, img: str, info: dict, specs: list,
                       gguf_rel: str, rules: Rules) -> list[dict]:
    """The measured best config for a MoE that does not fit VRAM (ITERATIONS 025d, 13.96 t/s @4K on Flash-Next IQ3_XXS):
    every routed expert on the SSD sink (alias TSV, RAM page cache + NVMe, hot experts cached in free VRAM), dense
    weights -sm layer biased to GPU0, the attached MTP head on GPU0 with verify batches through the sink (union)."""
    feats = info.get("features") or {}
    ub = rules.fact("ssd_tier_ubatch", 1024)
    ts = (rules.fact("ssd_tier_ts_by_model", {}) or {}).get(model_key(gguf_rel)) or rules.fact("ssd_tier_ts", [83, 15])
    lay = dict(copy.deepcopy(base), image=img, devices=[0, 1], split_mode="layer", tensor_split=list(ts), n_cpu_moe=0,
               ubatch=ub, batch=ub, threads=rules.fact("ssd_tier_threads", 16), no_warmup=True,
               mem_limit_gb=rules.fact("ram_tier_cap_gb", 31), env=dict(info.get("ssd_env") or {}),
               tiered_by=SSD_SINK)
    # an attached MTP head (a separate GGUF) drafts through the sink; without one the tier runs head-off
    heads = [sp for sp in specs if sp and sp["type"] == "draft-mtp" and sp.get("model")]
    out = []
    for sp in heads[:1] or [None]:
        v = copy.deepcopy(lay)
        if sp:
            v["spec"] = dict(sp, n_max=rules.fact("ssd_mtp_n", 2))
        args = ["--ssd-expert-source", SSD_ALIAS_TSV] + [str(x) for x in info.get("ssd_args") or []]
        args += tier_budget_args(rules, gguf_rel, info.get("ref", img), v, m.geometry)
        if sp:
            args += ["--spec-draft-device", "SYCL0"]
        v["extra_args"] = args
        if not placement(m, hw, v, rules)[1].ok:
            continue
        if feats.get("moe_q4_0_reorder") and m.is_moe:
            v["env"] = dict(v.get("env") or {}, GGML_SYCL_MOE_Q4_0_REORDER="1")
        v["label"] = f"{img}/ssd-tier" + ("+mtp" if sp else "")
        out.append(v)
    return out


def _rank_after_ssd(m: ModelProfile, out: list[dict], rules: Rules) -> None:
    """Measured layout lever (020a vs 010b, same model): where the planner emits an ssd-tier variant and the
    `layout:ssd-tier` lever measured on THIS geometry pays on decode without costing prefill beyond pp_noise, the
    n-cpu-moe tiered variants rank after it. Their own ceilings/efficiencies stay as computed (the reference is still the
    baseline-image tiered one). Other geometries rank by latency: the sink's gain does not transfer across architectures
    unmeasured (and their n-cpu-moe priors may well be right)."""
    if not any(is_ssd_tier(v) for v in out):
        return
    for v in out:
        if not v.get("n_cpu_moe") or is_ssd_tier(v):
            continue
        cls = v["predicted"]["cls"]
        g_tg, n = rules.geom_lever_gain("layout:ssd-tier", cls, v["engine"], "tg", m.geometry)
        g_pp, _ = rules.geom_lever_gain("layout:ssd-tier", cls, v["engine"], "pp", m.geometry)
        if n and g_tg > 1 + rules.fact("noise", 0.03) and g_pp > 1 - rules.fact("pp_noise", 0.05):
            v["predicted"]["ranked_below"] = {"layout": "ssd-tier", "lever": "layout:ssd-tier", "tg": g_tg,
                                              "pp": g_pp, "n": n}


def _tensor_arch_ok(m: ModelProfile, rules: Rules) -> bool:
    """031b: our llama build has no LLAMA_SPLIT_MODE_TENSOR for some architectures (deepseek2 / MLA: GLM-4.7-Flash)."""
    return m.arch not in (rules.fact("tensor_split_unsupported_arch", ["deepseek2"]) or [])


def enumerate_variants(m: ModelProfile, hw: Hardware, gguf_rel: str, ctx: int, rules: Rules,
                       available_images: list[str] | None = None) -> list[dict]:
    base = base_config(m, gguf_rel, ctx, rules)
    imgs = [k for k, v in rules.images.items() if v.get("engine", "llamacpp") == "llamacpp"
            and (available_images is None or v.get("ref") in available_images or k in available_images)
            and not v.get("disabled")]
    out = []
    specs = [None] + discover_drafts(m, gguf_rel, rules)
    for img in imgs:
        info = rules.images[img]
        layouts = []
        one = dict(copy.deepcopy(base), image=img)
        both = rules.fact("require_both_gpus", False)        # owner 08:40Z: every benchmark on both B50s
        fits_one = placement(m, hw, one, rules)[1].ok
        if fits_one and both and rules.fact("try_kv_only_split", False):     # measured slower (004/004c): off
            r = dict(copy.deepcopy(base), image=img, devices=[0, 1], split_mode="layer", tensor_split=[0, 1],
                     gpu0w_gpu1kv=True, override_tensor=["blk\\..*=SYCL0", "output.*=SYCL0"])
            if placement(m, hw, r, rules)[1].ok:
                layouts.append(("gpu0w-gpu1kv", r))
        if fits_one and (not both or rules.fact("one_gpu_weights_rule", True)):
            # owner 17:05Z supersedes 08:40Z for models that fit one card: all on GPU0, GPU1 only as spill
            # (measured 004b: same speed as the two-card split, GPU1 freed)
            layouts.append(("one-card", one))
        if not fits_one:
            lay = _balanced_split(m, hw, dict(base, image=img), rules, "layer")
            if lay:
                layouts.append(("layer", lay))
            if info.get("tensor_split_ok") and _tensor_arch_ok(m, rules):
                ten = _balanced_split(m, hw, dict(base, image=img), rules, "tensor")
                if ten:
                    ten["env"] = dict(ten.get("env") or {}, GGML_SYCL_DEV2DEV_MEMCPY="2", **(info.get("tensor_env") or {}))
                    layouts.append(("tensor", ten))
        if layouts and m.is_moe is False and info.get("tensor_split_ok") and _tensor_arch_ok(m, rules) \
                and layouts[0][0] == "one-card" \
                and rules.fact("try_tensor_for_one_card_dense", True) and not rules.fact("one_gpu_weights_rule", True):
            ten = _balanced_split(m, hw, dict(base, image=img), rules, "tensor")
            if ten:
                ten["env"] = dict(ten.get("env") or {}, GGML_SYCL_DEV2DEV_MEMCPY="2", **(info.get("tensor_env") or {}))
                layouts.append(("tensor", ten))
        ssd_only = ssd_only_image(info)
        needs_tier = not layouts and m.is_moe       # does not fit one card or a balanced two-card split
        if ssd_only:
            layouts = []
        if needs_tier and not ssd_only:
            tb = dict(copy.deepcopy(base), image=img, ubatch=rules.fact("tiered_ubatch", 2048),
                      batch=rules.fact("tiered_ubatch", 2048), no_warmup=True,
                      threads=rules.fact("tiered_threads", 16))
            t = _tiered_layout(m, hw, tb, rules)          # solved with the final ubatch (compute buffer)
            if t:
                _, fit = placement(m, hw, t, rules)
                host = m.bytes_by_class.get("embed", 0)        # token / per-layer embedding tables stay mmapped on host
                # the prompt cache and the checkpoints are anonymous memory charged to the same cgroup (r4 item 4)
                t["mem_limit_gb"] = int(min(rules.fact("ram_tier_cap_gb", 31), (fit.cpu_expert_bytes + host
                                            + fit.host_cache_bytes) / 1e9 + rules.fact("ram_tier_headroom_gb", 3)) + 0.999)
                layouts.append(("tiered", t))
        for name, lay in layouts:
            for sp in specs:
                v = copy.deepcopy(lay)
                v["spec"] = sp
                if sp and name == "tiered":
                    if rules.fact("mtp_on_tiered", True) is False:
                        continue
                    # the MTP block lives on GPU1 with the head: solve the tiered layout again with it
                    tb2 = dict(copy.deepcopy(lay), spec=sp, tensor_split=None, n_cpu_moe=0)
                    v2 = _tiered_layout(m, hw, tb2, rules)
                    if not v2:
                        continue
                    _, f2 = placement(m, hw, v2, rules)
                    v2["mem_limit_gb"] = int(min(rules.fact("ram_tier_cap_gb", 31), (f2.cpu_expert_bytes
                                                 + m.bytes_by_class.get("embed", 0) + f2.host_cache_bytes) / 1e9
                                                 + rules.fact("ram_tier_headroom_gb", 3)) + 0.999)
                    v = v2
                if sp:
                    _, fit = placement(m, hw, v, rules)
                    if not fit.ok:
                        continue
                feats = rules.images.get(img, {}).get("features", {})
                # 017a: the trimmed head cannot be cut from a tensor-split output tensor (meta-backend chunk assert)
                if sp and sp["type"] == "draft-mtp" and not sp.get("model") and feats.get("mtp_trim") \
                        and v.get("split_mode") != "tensor":
                    # ITERATIONS 005b: trimmed MTP draft head +16 % on qwen35 (output unchanged: target head intact)
                    v["env"] = dict(v.get("env") or {}, LLAMA_MTP_DRAFT_VOCAB=str(rules.fact("mtp_trim_vocab", 98304)))
                if feats.get("moe_q4_0_reorder") and m.is_moe:
                    v["env"] = dict(v.get("env") or {}, GGML_SYCL_MOE_Q4_0_REORDER="1")
                v["label"] = f"{img}/{name}" + (f"+{sp['type'].replace('draft-', '')}" if sp else "")
                out.append(v)
        if needs_tier and (info.get("features") or {}).get("ssd_tier"):
            out += _ssd_tier_variants(m, hw, base, img, info, specs, gguf_rel, rules)
    # KV policy (owner rule): f16 on GPU first; KV to RAM before quantising; quantise only as last resort
    if not out:
        for img in imgs:
            if ssd_only_image(rules.images[img]):
                continue
            for kvt, off in (("f16", False), ("q8_0", True)):
                v = dict(copy.deepcopy(base), image=img, kv_type=kvt, kv_offload=off)
                if placement(m, hw, v, rules)[1].ok:
                    v["label"] = f"{img}/one-card/kv-{kvt}{'' if off else '-ram'}"
                    out.append(v)
                    break
    out += strata_variants(m, hw, gguf_rel, ctx, rules)
    out = [with_host_cache(m, hw, v, rules) for v in out]
    for v in out:
        v["predicted"] = predict(m, hw, v, rules)
    _rank_after_ssd(m, out, rules)
    return out


def strata_variants(m: ModelProfile, hw: Hardware, gguf_rel: str, ctx: int, rules: Rules) -> list[dict]:
    """Strata SYCL path (engine/strata): every expert resident on the two cards, MTP drafts."""
    from . import strata_path
    out = []
    for name, e in rules.engines.items():
        if not name.startswith("strata-q36") or not e.get("servable") or not strata_path.supports(m, e):
            continue
        if ctx > e.get("max_ctx", 0):
            continue
        k = strata_path.choose_split(m, ctx, rules.fact("vram_usable_gib", 15.66), rules.fact("vram_margin_gib", 0.4))
        if k is None:
            continue
        for sp in ([None, {"type": "draft-mtp", "n_max": rules.fact("mtp_draft_n", 3)}] if m.has_mtp else [None]):
            v = {"engine": name, "image": "strata", "runtime_image": e.get("runtime_image", "dfd8e9bfdc67"),
                 "binary": e.get("binary", "").split("engine/strata/")[-1] or "build-sycl-aot/strata-q36",
                 "gguf": gguf_rel, "devices": [0, 1], "split_mode": "layer", "layer_split": k,
                 "tensor_split": ts_for_blocks(k, m.n_layers), "n_cpu_moe": 0, "ctx": ctx, "ubatch": 512, "batch": 512,
                 "fa": True, "kv_type": "f32", "kv_offload": True, "spec": sp, "threads": None, "no_warmup": False,
                 "mem_limit_gb": None, "env": {}, "label": f"strata/layer{k}" + ("+mtp" if sp else "")}
            out.append(v)
    return out


def strata_option(m: ModelProfile, hw: Hardware, ctx: int, rules: Rules) -> dict | None:
    """Strata engines are geometry-specific builds: report them, and only offer as a candidate when
    the engine is servable through an OpenAI-compatible endpoint with logprobs (quality gate)."""
    for name, e in rules.engines.items():
        if not name.startswith("strata"):
            continue
        g = e.get("geometry", {})
        if m.arch != g.get("arch") or m.n_layers != g.get("n_layers") or m.n_expert != g.get("n_expert"):
            continue
        meas = e.get("measured", {})
        return {"engine": name, "servable": bool(e.get("servable")), "max_ctx": e.get("max_ctx"),
                "fits_ctx": ctx <= e.get("max_ctx", 0), "measured": meas, "reason": e.get("reason", "")}
    return None


def inferssd_option(rules: Rules) -> dict:
    e = rules.engines.get("inferssd", {})
    return {"engine": "inferssd", "status": e.get("status", "unproven"), "reason": e.get("reason", "")}


# ------------------------------------------------------------------ measured-best override

MEASURED_BEST_VOLATILE = ("label", "why", "predicted", "role", "step")


def image_available(rules: Rules, img: str, available_images: list[str] | None) -> bool:
    info = rules.images.get(img)
    return bool(info is not None and not info.get("disabled")
                and (available_images is None or info.get("ref") in available_images or img in available_images))


def measured_best_variant(m: ModelProfile, hw: Hardware, gguf_rel: str, ctx: int, rules: Rules,
                          available_images: list[str] | None = None) -> dict | None:
    """rules.measured_best[model_key]: the best config measured on the ae-speed yardstick (ITERATIONS 041a/043a). It
    beats every physics prediction for this model: planned as `<image>/measured-best` with the measured tg/pp (the
    physics prediction kept beside it). Ignored when its image is not available, its gguf is another model, or the
    measurement is incomplete. Above its measured ctx (council r5 item 1) it is planned at the requested ctx as
    `<image>/measured-best@<measured ctx>` when the physics fit passes or a rules.measured_fit row shows the same config
    loaded at >= that ctx; else ignored."""
    tbl = rules.data.get("measured_best")
    e = tbl.get(model_key(gguf_rel)) if isinstance(tbl, dict) else None
    if not isinstance(e, dict) or not isinstance(e.get("config"), dict):
        return None
    meas = e.get("measured") or {}
    tg, pp = meas.get("tg"), meas.get("pp")
    src = e["config"]
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)      # noqa: E731
    if not (num(tg) and num(pp) and tg > 0 and pp > 0):
        return None
    c = src.get("ctx")
    if src.get("gguf") != gguf_rel or not (isinstance(c, int) and not isinstance(c, bool)):
        return None
    img = src.get("image")
    if not isinstance(img, str) or not image_available(rules, img, available_images):
        return None
    cfg = base_config(m, gguf_rel, src["ctx"], rules)
    cfg.update({k: copy.deepcopy(v) for k, v in src.items() if k not in MEASURED_BEST_VOLATILE})
    cfg["label"] = f"{img}/measured-best"
    fit_basis = None
    if c < ctx:
        cfg["ctx"] = ctx
        if placement(m, hw, cfg, rules)[1].ok:
            fit_basis = "physics"
        else:
            row = measured_fit_row(m, gguf_rel, cfg, rules)
            if row is None:
                return None
            fit_basis = f"measured_fit {row.get('src')}"
        cfg["label"] = f"{img}/measured-best@{c}"
    cfg = with_host_cache(m, hw, cfg, rules)
    phys = predict(m, hw, cfg, rules)
    wl = rules.fact("workload", {"prompt": 4096, "gen": 512})
    pred = dict(phys)
    pred.update({"tg": round(tg, 2), "pp": round(pp, 1),
                 "latency_s": round(wl["prompt"] / max(pp, 1e-9) + wl["gen"] / max(tg, 1e-9), 2),
                 "basis": "measured-best", "measured": copy.deepcopy(meas), "measured_src": e.get("src"),
                 "physics": {"tg": phys["tg"], "pp": phys["pp"], "latency_s": phys["latency_s"]}})
    if fit_basis:
        # the measurement was at ctx c; the fit at the requested ctx is the physics one or a measured load
        pred.update({"measured_ctx": c, "fit_basis": fit_basis, "fit": True})
        pred["physics"]["fit"] = phys["fit"]
    cfg["predicted"] = pred
    return cfg


# keys that do not decide whether a config loads at a ctx: the image (same engine), its env switches, the ctx itself
MEASURED_FIT_IGNORE = MEASURED_BEST_VOLATILE + ("image", "env", "ctx")


def measured_fit_row(m: ModelProfile, gguf_rel: str, cfg: dict, rules: Rules) -> dict | None:
    """rules.measured_fit: configs measured to load and run at a ctx (0513 tools/fit128k.py, -c 135168, ~128K-token
    prompt). The first ok row of this model whose config (on base_config) equals cfg on every key but
    MEASURED_FIT_IGNORE (an empty or null value counts as absent: `extra_args: []`), with the same engine and a ctx >=
    cfg's; else None."""
    def key(d: dict) -> dict:
        return {k: v for k, v in d.items() if k not in MEASURED_FIT_IGNORE and v not in (None, [], {})}
    want = key(cfg)
    for row in rules.measured_fit:
        rc = row.get("config") if isinstance(row, dict) else None
        if not isinstance(rc, dict) or row.get("model") != model_key(gguf_rel) or row.get("ok") is not True:
            continue
        c = rc.get("ctx")
        if not (isinstance(c, int) and not isinstance(c, bool)) or c < cfg["ctx"] or rc.get("gguf") != gguf_rel:
            continue
        full = base_config(m, gguf_rel, c, rules)
        full.update(rc)
        if key(full) == want:
            return row
    return None


# an unmeasured variant whose physics tg is above this multiple of the model's measured tg ranks below the others
MEASURED_TG_RATIO_MAX = 1.5


def _rank_below_measured(gguf_rel: str, ctx: int, variants: list[dict], rules: Rules) -> None:
    """Above the measured ctx (council r5 item 1): physics predictions far above what the model measured (Flash-Next
    tiered ~103 t/s physics vs 18.1 measured) rank below the others, so a dropped measured-best does not hand the plan
    to an unmeasured layout (upstream/tiered)."""
    e = rules.measured_best.get(model_key(gguf_rel))
    if not isinstance(e, dict) or not isinstance(e.get("config"), dict):
        return
    tg, c = (e.get("measured") or {}).get("tg"), e["config"].get("ctx")
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)      # noqa: E731
    if not (num(tg) and tg > 0 and isinstance(c, int) and not isinstance(c, bool) and ctx > c):
        return
    for v in variants:
        p = v["predicted"]
        if p.get("ranked_below") or p.get("basis") == "measured-best":
            continue
        if p["tg"] > MEASURED_TG_RATIO_MAX * tg:
            p["ranked_below"] = {"lever": "measured-best", "tg": p["tg"], "measured_tg": tg,
                                 "max_ratio": MEASURED_TG_RATIO_MAX}


# ------------------------------------------------------------------ candidate choice

LEVERS = ("image", "split_mode", "spec", "kv_type", "ubatch", "n_cpu_moe", "tensor_split", "gpu0w_gpu1kv")


def _diff(a: dict, b: dict) -> list[str]:
    return [k for k in LEVERS if a.get(k) != b.get(k)]


def plan(m: ModelProfile, hw: Hardware, gguf_rel: str, rules: Rules, ctx: int | None = None,
         reference: dict | None = None, available_images: list[str] | None = None, budget: int = 3) -> dict:
    ctx = ctx or rules.fact("ctx_default", 32768)
    variants = [v for v in enumerate_variants(m, hw, gguf_rel, ctx, rules, available_images)
                if v["predicted"]["fit"] or v["predicted"]["nvme_gb"] > 0]
    _rank_below_measured(gguf_rel, ctx, variants, rules)
    variants.sort(key=lambda v: (bool(v["predicted"].get("ranked_below")), v["predicted"]["latency_s"]))
    mb = measured_best_variant(m, hw, gguf_rel, ctx, rules, available_images)
    if mb:
        # measured beats predicted: ranked first; an enumerated variant with the same config is the same candidate
        mid = config_id(mb)
        variants = [mb] + [v for v in variants if config_id(v) != mid]
    chosen: list[dict] = []
    if reference:
        ref = copy.deepcopy(reference)
        ref.setdefault("label", "reference")
        ref["role"] = "reference"
        ref["predicted"] = predict(m, hw, ref, rules)
        chosen.append(ref)
    else:
        # most conservative feasible variant = reference: baseline image, no speculation
        # (the measured-best variant is the best-predicted candidate, not the reference, unless it is the only one)
        others = [v for v in variants if v is not mb] or variants
        cons = [v for v in others if not v.get("spec") and v["image"] == rules.fact("baseline_image", "prod")]
        if cons or others:
            r = copy.deepcopy((cons or others)[0])
            r["role"] = "reference"
            chosen.append(r)
    ids = {config_id(c) for c in chosen}
    best = next((v for v in variants if config_id(v) not in ids), None)
    if best and len(chosen) < budget:
        best_is_mb = best is mb
        best = copy.deepcopy(best)
        best["role"] = "best-predicted"
        chosen.append(best)
        ids.add(config_id(best))
        # ablation: one lever away from best (crit "without:X"); spec first (it touches output), then
        # the lever with the fewest observations behind its prediction
        def ablation_of(anchor: dict) -> dict | None:
            order = ["spec", "image", "split_mode", "kv_type", "n_cpu_moe", "ubatch"]
            ref_diff = set(_diff(anchor, chosen[0])) if chosen else set()
            # draft heads (owner 03:20Z): with/without speeds are always reported, so the spec lever is ablated first
            order = ["spec"] + [l for l in order[1:] if l in ref_diff] + [l for l in order[1:] if l not in ref_diff]
            for lever in order:
                # a lever's forced layout consequences (MTP on a tiered model moves blocks) belong to the lever
                follow = {"tensor_split", "n_cpu_moe"} if lever == "spec" else {"tensor_split"}
                opts = [v for v in variants if config_id(v) not in ids
                        and (d := _diff(v, anchor)) and lever in d and set(d) - follow == {lever}]
                # prefer stepping back to the reference's value of the lever (attributes the gain)
                opts.sort(key=lambda v: (not chosen or v.get(lever) != chosen[0].get(lever),
                                         v["predicted"]["latency_s"]))
                if opts:
                    return opts[0]
            return None
        anchor = best
        abl = ablation_of(best)
        if abl is None and best_is_mb:
            # nothing is one lever away from the measured best: the ablation of the best physics prediction, as
            # without the override
            anchor = next((v for v in variants[1:] if config_id(v) not in ids), None)
            abl = ablation_of(anchor) if anchor is not None else None
        # several engine paths: the third pass goes to the best variant of the OTHER path (the unit's paths
        # trade decode against prefill; the workload decides, so both must be measured)
        other = next((v for v in variants if v["engine"] != best["engine"] and config_id(v) not in ids
                      and not (chosen and v["engine"] == chosen[0]["engine"] and v["engine"] == best["engine"])), None)
        if other and len({v["engine"] for v in variants}) > 1:
            abl = copy.deepcopy(other)
            abl["role"] = "best-other-path"
            chosen.append(abl)
            abl = None
        if abl and len(chosen) < budget:
            abl = copy.deepcopy(abl)
            abl["role"] = "ablation:" + _diff(abl, anchor)[0]
            chosen.append(abl)
    return {"model": m.name, "fingerprint": m.fingerprint, "gguf": gguf_rel, "ctx": ctx,
            "hardware": hw.fingerprint(), "candidates": chosen[:budget],
            "variants": variants, "strata": strata_option(m, hw, ctx, rules), "inferssd": inferssd_option(rules)}
