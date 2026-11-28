#!/usr/bin/env python3
"""Build rules.json from our hand-measured results (research/measured.md cites every number).

Each seed observation is turned into an observation record whose ceiling is computed by the SAME
placement/ceiling code the planner uses, so measured/ceiling efficiencies are self-consistent.
Re-running this keeps any observations/levers that came from sealed candidates (source != seed).
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ae.model import load_profile                      # noqa: E402
from ae.planner import SSD_SINK, base_config, config_class, placement   # noqa: E402
from ae.ceilings import ceiling                        # noqa: E402
from ae.probe import probe, save_measured              # noqa: E402
from ae.rules import Rules                             # noqa: E402

MROOT = "/srv/noevia-models"
Q9 = "models/Qwen3.5-9B-UD-Q4_K_XL/Qwen3.5-9B-UD-Q4_K_XL.gguf"
G12 = "models/gemma-4-12b-it-qat-q4_0/gemma-4-12b-it-qat-q4_0.gguf"
Q36 = "models/qwen36/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
Q36M = "candidates/qwen36-mtp/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
ORN = "candidates/hf-downloads/ornith-1.5-122b-q3/UD-Q3_K_XL/Ornith-1.5-122B-UD-Q3_K_XL-00001-of-00003.gguf"
Q27 = "candidates/hf-downloads/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf"
G26 = "models/gemma4-26b-qat/gemma-4-26B_q4_0-it.gguf"
FNIQ3 = "candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"

FACTS = {
    "baseline_image": {"value": "prod", "src": "production llama.cpp image, router/engines/llama.sh"},
    "ctx_default": {"value": 32768, "src": "router/router.toml (every llama.cpp entry uses 32768)"},
    "workload": {"value": {"prompt": 4096, "gen": 512},
                 "src": "objective: latency of a 4K-prompt/512-token request (agentic chat); crit KPIs reported separately"},
    "workload_ctx_fill": {"value": 4096, "src": "KV read per token at the workload depth"},
    "vram_usable_gib": {"value": 15.66, "src": "bigmodel/runs/orn-p2.server.log: 16303 MiB total, 16041 MiB free at start (SYCL0)"},
    "vram_margin_gib": {"value": 0.4, "src": "safety: xe silently spills VRAM to host (owner brief); size to fit"},
    "compute_buffer_base_gib": {"value": 0.35, "src": "estimate; refined from parsed 'compute buffer size' log lines"},
    "compute_buffer_gib_per_1024_ubatch": {"value": 0.35, "src": "orn-p2.server.log: SYCL0 compute 1082 MiB at -ub 2048 (SYCL1 596)"},
    "ram_reserve_gb": {"value": 18, "src": "owner: keep >= 18 GB free for production"},
    "ram_tier_cap_gb": {"value": 31, "src": "bigmodel/REPORT.md: --memory=31g RAM tier (Ornith Q3 fits, Q4 thrashes)"},
    "resident_services_gb": {"value": 13, "src": "MemTotal 61.5 GiB vs idle MemAvailable 48-53 GB with Kev/Laya/embeddings up (research/measured.md 5)"},
    "ram_tier_headroom_gb": {"value": 3, "src": "cgroup headroom over the CPU-expert bytes"},
    "tiered_vram_margin_gib": {"value": 1.5, "src": "010c: a GPU-packed tiered layout (-ts 81,17 ncm 35) spilled VRAM on Flash-Next Q4 (0.03 t/s); the balanced -ts 26,22 ncm 42 gives 6.3"},
    "tiered_ubatch": {"value": 2048, "src": "bigmodel/REPORT.md orn-p2 -ub 2048 -b 2048"},
    "tiered_threads": {"value": 16, "src": "bigmodel/REPORT.md orn-p2 -t 16"},
    "mtp_draft_n": {"value": 2, "src": "041a ae-speed v1: 27B built-in MTP n=2 22.38/21.61 vs n=3 21.37/20.57 (+5 %); earlier n=3 from bigmodel/Strata"},
    "mtp_on_tiered": {"value": True, "src": "owner 2026-11-12 03:20Z: draft heads on by default, gated by quality; prior from "
                      "bigmodel/REPORT.md orn-p2b (tg x0.94, prefill x0.53) so it ranks below no-MTP unless measured otherwise"},
    "tensor_sync_ms_per_layer": {"value": 0.3, "src": "fitted: Q27 tensor 15.34 t/s and Q36 tensor 47.46 t/s leave ~0.3 ms/layer over the bandwidth time"},
    "ts_bias_gpu0": {"value": 0.6, "src": "owner: -ts biased to GPU0; Strata q36 split 24/40, Ornith 36/49"},
    "require_both_gpus": {"value": True, "src": "owner 2026-11-12 08:40Z: every benchmark runs on both GPUs"},
    "one_gpu_weights_rule": {"value": True, "src": "owner 2026-11-12 17:05Z: weights that fit one GPU on GPU0, KV/buffers on GPU1, then RAM, then SSD"},
    "try_kv_only_split": {"value": False, "src": "ITERATIONS 004/004c: weights GPU0 + KV GPU1 costs ~0.6 ms per card switch, 2 per stateful layer (9B 42.5 -> 15.7 t/s); spill whole layers instead"},
    "mtp_attached_draft_n": {"value": 2, "src": "newmodels/DRAFTS.md: Gemma4-26B MTP head n=2 +19 % short decode, n=6 +12 %"},
    "ngram_size_m": {"value": 8, "src": "newmodels/DRAFTS.md: Qwen3-Coder-Next n-gram m=8 +17 %, greedy identical; GLM-4.7 no gain"},
    "separate_draft_models": {"value": False, "src": "newmodels/DRAFTS.md: E2B draft for Gemma4-26B -53..-70 %, Qwen3-0.6B for Coder-Next failed / slower"},
    "mtp_trim_gain": {"value": 1.163, "src": "ITERATIONS 005a/005b: 43.6 -> 50.7 t/s, the trim alone (same build, same MTP n)"},
    "mtp_trim_vocab": {"value": 98304, "src": "ITERATIONS 005b: PR 31037 trimmed MTP draft head, 9B 43.6 -> 50.7 t/s"},
    "try_tensor_for_one_card_dense": {"value": True, "src": "Q27 tensor +57% decode vs layer (llama-upstream/sweeps/base-27b-tensor.md)"},
    "kv_quant_last": {"value": True, "src": "owner rule: offload KV to RAM / other GPU before quantising"},
    "no_warmup_tiered": {"value": True, "src": "bigmodel/REPORT.md: --no-warmup essential for mmapped tiered MoE"},
    "moe_cache_mib": {"value": "avoid", "src": "bigmodel/REPORT.md orn-p1: --cpu-moe --moe-cache-mib unusable at Q4 sizes"},
    "failed_to_fit_is_not_spill": {"value": True, "src": "research/measured.md lesson 8: printed on every -ngl 99 run"},
    "quality_gate": {"value": {"kld_mean": 0.05, "kld_p99": 0.5, "ppl_ratio": 1.05, "top1_min": 0.90,
                               "g2_kl_mean": 0.05, "g2_top1_min": 0.90, "smoke_drop_max": 1},
                     "src": "crit-eval protocol.json 'preserve' budgets (research/crit.md) + smoke may lose at most 1 of 10"},
    "noise": {"value": 0.03, "src": "crit ablation noise threshold (3%)"},
    "pp_noise": {"value": 0.05, "src": "lead 04:45Z: a decode win may cost prefill up to 5 % (tiered prefill noise, e.g. 014 -3.8 %)"},
    "tensor_split_unsupported_arch": {"value": ["deepseek2"], "src": "031b: LLAMA_SPLIT_MODE_TENSOR not implemented for deepseek2 (MLA, GLM-4.7-Flash) in our build"},
    # SSD expert tier (ssd-tier layout, images with features.ssd_tier): the measured best config of ITERATIONS 025d
    "ssd_tier_ubatch": {"value": 1024, "src": "ITERATIONS 020a/025c/025d: -ub 1024 -b 1024 on the SSD tier (010: ub 2048 compute "
                        "buffer 2033 MiB did not fit next to the tier)"},
    "ssd_tier_threads": {"value": 16, "src": "ITERATIONS 020a/025c/025d: -t 16 (the sink's CPU expert misses)"},
    "ssd_mtp_n": {"value": 2, "src": "ITERATIONS 025d: attached MTP head n=2, acceptance 0.65, 13.96 t/s @4K; must stay < "
                  "AE_VERIFY_MAX 4 (Fable review, ITERATIONS goal 3)"},
    "ssd_tier_ts": {"value": [83, 15], "src": "ITERATIONS 020a/025c/025d: -sm layer -ts 83,15 (dense weights on the fast-link GPU0, "
                    "free VRAM is the tier's cache); default when ssd_tier_ts_by_model has no entry for the model"},
}

IMAGES = {
    "ae-llama": {"ref": "autoengine-llama:5d5b093-hotx", "engine": "llamacpp", "tensor_split_ok": True, "has_perplexity": False,
                 "tool": "/app/llama-server", "features": {"mtp_trim": True, "moe_q4_0_reorder": True},
                 # 017b/017c: separate SYCL contexts select the old allreduce exchange (upstream 2c93f0b6e aborts in L0)
                 "tensor_env": {"SYCL_ENABLE_DEFAULT_CONTEXTS": "0"},
                 "src": "our engine/llama (combo + PR 31037/31415 + Q4_0 MoE reorder); ITERATIONS 005a/005b/008; "
                        "tensor split works with SYCL_ENABLE_DEFAULT_CONTEXTS=0 (017b/017c: 27B 23.1 t/s)"},
    "prod": {"ref": "dfd8e9bfdc67", "engine": "llamacpp", "tensor_split_ok": True, "has_perplexity": False,
             "tool": "/app/llama-server", "src": "research/measured.md image A (build 11804)"},
    "combo": {"ref": "llama-sycl:459ab1cd-combo-b50", "engine": "llamacpp", "tensor_split_ok": False,
              "has_perplexity": True, "tool": "/app/llama-server", "perplexity": ["/app/llama", "perplexity"],
              "src": "image B; tensor split aborts cmdlist_hw.inl:3310 (llama-upstream/logs/combo-35b-tensor.raw)"},
    "upstream": {"ref": "llama-sycl:2cbe0ec4-b50", "engine": "llamacpp", "tensor_split_ok": False,
                 "has_perplexity": True, "tool": "/app/llama-server", "perplexity": ["/app/llama", "perplexity"],
                 "src": "image C: 27% slower prefill than combo (newmodels/NOTES.md)"},
    "ae-llama-ssd": {"ref": "autoengine-llama:5d5b093-hotx", "engine": "llamacpp", "tensor_split_ok": True, "has_perplexity": False,
                     "tool": "/app/llama-server",
                     "features": {"ssd_tier": True, "verify_batch": True, "mtp_trim": True, "moe_q4_0_reorder": True},
                     "tensor_env": {"SYCL_ENABLE_DEFAULT_CONTEXTS": "0"},
                     # serves only the ssd-tier layout until the vbatch build is the one default build (goal 3)
                     "ssd_tier_only": True,
                     # static SSD-sink flags of 025d; the planner adds --ssd-expert-source {ssd_alias_tsv}, the learned
                     # --ssd-vram-budget(-pinned) and, with a head, --spec-draft-device SYCL0
                     "ssd_args": ["--fit", "off", "--defer-experts", "--no-repack", "--cache-ram", "0",
                                  "--ssd-host-headroom-mib", "22528", "--ssd-host-budget-mib", "20000"],
                     "ssd_env": {"AE_VERIFY_MAX": "4", "AE_MTP_EXPERTS": "auto", "AE_VERIFY_MODE": "union", "GGML_SYCL_B50LINK_RING": "1"},
                     "src": "our engine/llama vbatch build (combo + ported InferSSD sink + SYCL expert tier + verify batches); "
                            "ITERATIONS 020a (13.9 t/s head off, UD-Q4), 025c (IQ3_XXS head off 13.37 @4K), 025d (IQ3_XXS + MTP "
                            "n=2, union verify, 13.96 @4K = goal 1); ref is a placeholder until the final tag is set"},
}

ENGINES = {
    "llamacpp": {"servable": True},
    "strata-q36": {
        "servable": True, "max_ctx": 32768, "binary": "engine/strata/build-sycl-aot/strata-q36",
        "runtime_image": "dfd8e9bfdc67",
        "geometry": {"arch": "qwen35moe", "n_layers": 40, "n_expert": 256},
        "measured": {"tg_mtp3": 76.4, "tg_mtp0": 45.95, "pp_4k": 486.7, "gguf": Q36M},
        "reason": "unit path: Strata serve/server.py (OpenAI, streaming, tools) + our q36 engine with logprobs=K LP lines "
                  "(autoengine patch) + tokenizer pack from the GGUF; 76.4 t/s measured at 8K (strata-q36/WRITEUP.md)"},
    "strata-flash-next": {
        "servable": True, "max_ctx": 32768,
        "geometry": {"arch": "qwen3next-flash", "n_layers": 49, "n_expert": 512},
        "reason": "router entries exist (router/router.toml); geometry-specific build"},
    "inferssd": {"status": "unproven", "results_dir": "~/noevia-work/inferssd/runs",
                 "reason": "no measured t/s yet (inferssd/runs empty); experts run on the CPU sink on non-CUDA "
                           "backends; jobs 0100/0101 will tell (research/measured.md section 4)"},
}

# (model, cfg overrides, measured {tg, pp}, ctx_fill of the tg measurement, pp ubatch, source)
SEEDS = [
    (Q36M, {"engine": "strata-q36", "image": "strata", "devices": [0, 1], "split_mode": "layer", "layer_split": 24,
            "tensor_split": [47, 35], "ctx": 8192, "ubatch": 512, "batch": 512, "kv_type": "f32"},
     {"tg": 45.95, "pp": 508.5}, 300, 512, "strata-q36/WRITEUP.md mtp0 (decode 45.7-46.2 short, pp 508.5 @4.4K)"),
    (Q9, {}, {"tg": 31.3, "pp": 545.8}, 200, 1024, "router/SMOKE.md tg; evals leaderboard-pass1 pp median"),
    (G12, {"ubatch": 512}, {"tg": 24.49, "pp": 734.96}, 0, 512, "b50-expansion/r3-sycl-gemma-4-12b-it-qat-q4_0.gguf.txt"),
    (Q36, {"devices": [0, 1], "split_mode": "layer"}, {"tg": 44.87, "pp": 963.79}, 0, 1024,
     "llama-upstream/sweeps/base-35b-layer.md"),
    (Q36, {"devices": [0, 1], "split_mode": "tensor", "env": {"GGML_SYCL_DEV2DEV_MEMCPY": "2"}},
     {"tg": 47.46, "pp": 937.10}, 0, 1024, "llama-upstream/sweeps/base-35b-tensor.md"),
    (Q36, {"image": "combo", "devices": [0, 1], "split_mode": "layer"}, {"tg": 44.96, "pp": 1474.12}, 0, 1024,
     "llama-upstream/sweeps/combo-35b-layer.md"),
    (Q36, {"image": "upstream", "devices": [0, 1], "split_mode": "layer"}, {"tg": 45.05, "pp": 1068.78}, 0, 1024,
     "llama-upstream/sweeps/up-2cbe0ec4-35b-layer.md"),
    (Q27, {"devices": [0, 1], "split_mode": "tensor", "env": {"GGML_SYCL_DEV2DEV_MEMCPY": "2"}},
     {"tg": 15.34, "pp": 557.60}, 0, 1024, "llama-upstream/sweeps/base-27b-tensor.md"),
    (Q27, {"devices": [0, 1], "split_mode": "layer"}, {"tg": 9.75, "pp": 427.64}, 0, 1024,
     "b50-expansion/sweeps/d1-27b-layer.md"),
    (G26, {"devices": [0, 1], "split_mode": "layer"}, {"tg": 33.18, "pp": 1112.23}, 0, 1024,
     "b50-expansion/sweeps/c2-26b-layer.md"),
    (ORN, {"devices": [0, 1], "split_mode": "layer", "tensor_split": [36, 13], "n_cpu_moe": 29, "ubatch": 2048,
           "batch": 2048, "ctx": 40960, "threads": 16, "no_warmup": True, "mem_limit_gb": 31},
     {"tg": 14.75, "pp": 244.0}, 4096, 2048, "bigmodel/REPORT.md orn-p2 (warm 14.5-15.0; 4K pp 244)"),
]
# the SSD tier, head off (the efficiency prior of the moe-ssd-tiered class; the head-on gain is the lever above)
SSD_SEEDS = [
    (FNIQ3, {"image": "ae-llama-ssd", "devices": [0, 1], "split_mode": "layer", "tensor_split": [83, 15], "n_cpu_moe": 0,
             "ubatch": 1024, "batch": 1024, "ctx": 32768, "threads": 16, "no_warmup": True, "mem_limit_gb": 31,
             "tiered_by": SSD_SINK},
     {"tg": 13.372, "pp": 51.371}, 4096, 1024,
     "ITERATIONS 025c (IQ3_XXS head off on 877f31c-vbatch: 13.37 t/s @4K, prefill 51.4, smoke 8/10)"),
]

LEVERS = [
    {"lever": "layout:ssd-tier", "cls": "moe-tiered", "engine": "llamacpp", "geom": "qwen4exp:48:512:1769",
     "ratio_tg": round(13.918 / 7.500, 3),
     "ratio_pp": round(72.913 / 42.937, 3),
     "src": "ITERATIONS 020a (SSD sink, f3e72d7-vbatch: 13.9 tg / 72.9 pp) vs 010b (n-cpu-moe -ts 26,22 ncm 42, b303b74: "
            "7.5 / 42.9), Flash-Next UD-Q4_K_XL, both head off, our builds"},
    {"lever": "spec:draft-mtp", "cls": "moe-ssd-tiered", "engine": "llamacpp", "ratio_tg": round(13.963 / 13.372, 3),
     "ratio_pp": round(50.305 / 51.371, 3),
     "src": "ITERATIONS 025d (attached MTP head n=2, union verify: 13.96 @4K, pp 50.3) vs 025c (head off: 13.37 @4K, "
            "pp 51.4), Flash-Next IQ3_XXS, image 877f31c-vbatch"},
    {"lever": "spec:draft-mtp", "cls": "moe-vram", "engine": "llamacpp", "ratio_tg": 1.19,
     "src": "newmodels/DRAFTS.md Gemma4-26B attached MTP head n=2: 48.1 vs 40.4 t/s short decode"},
    {"lever": "spec:ngram-simple", "cls": "moe-tiered", "engine": "llamacpp", "ratio_tg": 1.178, "ratio_pp": 1.13,
     "src": "newmodels/DRAFTS.md Qwen3-Coder-Next n-gram m=8: 29.1 vs 24.7 t/s short, pp 804 vs 710"},
    {"lever": "spec:draft-mtp", "cls": "moe-vram", "engine": "llamacpp", "ratio_tg": round(45.5 / 43.7, 3),
     "src": "b50-expansion/sweeps/m35-mtp2.txt vs m35-base.txt (n_max 2, acceptance 0.83)"},
    {"lever": "spec:draft-mtp", "cls": "dense-2gpu", "engine": "llamacpp", "ratio_tg": round(32.5 / 13.4, 3),
     "src": "bigmodel/REPORT.md Qwen3.8-27B Q6 tensor: MTP n=3 short tg 32.5 vs 13.4 without"},
    {"lever": "spec:draft-mtp", "cls": "moe-tiered", "engine": "llamacpp", "ratio_tg": 0.94, "ratio_pp": 0.53,
     "src": "bigmodel/REPORT.md orn-p2b vs orn-p2 (median of short/4K/32K tg ratios; pp 129/244)"},
    {"lever": "kv:q8_0", "cls": "moe-vram", "engine": "llamacpp", "ratio_tg": round(39.20 / 42.48, 3),
     "ratio_pp": round(936.72 / 924.95, 3), "src": "b50-expansion/sweeps/c2-35b-layer-kvq8.md @d8192"},
    {"lever": "spec:draft-mtp", "cls": "moe-vram", "engine": "strata-q36", "ratio_tg": round(76.4 / 45.95, 3),
     "ratio_pp": round(486.7 / 508.5, 3), "src": "strata-q36/WRITEUP.md mtp3 vs mtp0"},
]

FNQ4 = "candidates/hf-downloads/qwen3.8-flash-next-q4/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
HAND_TUNED = {
    FNQ4: {"cfg": {"image": "upstream", "devices": [0, 1], "split_mode": "layer", "tensor_split": [26, 22], "n_cpu_moe": 42,
                   "ubatch": 1024, "batch": 1024, "ctx": 32768, "threads": 16, "no_warmup": True, "mem_limit_gb": 31},
           "measured": {"tg": 6.3, "pp": 111.0},
           "src": "newmodels/runs/qwen3.8-flash-next-q4 (b50-sonnet 0043g): 6.3 t/s @4K, 8.4 short, pp 111", "router_name": "qwen3.8-flash-next"},
    Q9: {"cfg": {"image": "prod", "devices": [0], "ubatch": 1024, "ctx": 32768},
         "measured": {"tg": 31.3, "pp": 545.8}, "src": "router/router.toml qwen3.5-9b; router/SMOKE.md",
         "router_name": "qwen3.5-9b"},
    G12: {"cfg": {"image": "prod", "devices": [0], "ubatch": 1024, "ctx": 32768},
          "measured": {"tg": 24.49, "pp": 734.96}, "src": "router/router.toml gemma-4-12b; b50-expansion r3",
          "router_name": "gemma-4-12b"},
    Q36M: {"cfg": {"image": "prod", "devices": [0, 1], "split_mode": "tensor", "ctx": 32768,
                   "env": {"GGML_SYCL_DEV2DEV_MEMCPY": "2"}},
           "measured": {"tg": 47.46, "pp": 937.10}, "src": "router/router.toml qwen3.6-35b-a3b (tensor + DEV2DEV=2)",
           "router_name": "qwen3.6-35b-a3b"},
    Q36: {"cfg": {"image": "prod", "devices": [0, 1], "split_mode": "tensor", "ctx": 32768,
                  "env": {"GGML_SYCL_DEV2DEV_MEMCPY": "2"}},
          "measured": {"tg": 47.46, "pp": 937.10}, "src": "router/router.toml qwen3.6-35b-a3b"},
    ORN: {"cfg": SEEDS[-1][1], "measured": {"tg": 14.75, "pp": 244.0},
          "src": "bigmodel/REPORT.md orn-p2; evals/models/ornith-122b.conf", "router_name": "ornith-122b"},
}


def seed_observations(rules: Rules, hw, row: tuple, old_seed: list) -> list[dict]:
    """One seed row -> its observation (ceiling from the planner's own placement/ceiling code)."""
    gg, over, meas, fill, ub, src = row
    if not os.path.exists(os.path.join(MROOT, gg)):
        # model deleted (history row): keep the observation computed while it existed
        kept = [o for o in old_seed if o["model"] == gg and o.get("src") == src]
        print(f"{os.path.basename(gg)[:34]:34s} file gone: kept {len(kept)} stored observation(s)")
        return kept
    m = load_profile(os.path.join(MROOT, gg))
    cfg = base_config(m, gg, over.get("ctx", 32768), rules)
    cfg.update(over)
    pl, fit = placement(m, hw, cfg, rules)
    c = ceiling(m, hw, pl, ctx_fill=fill, ubatch=ub)
    cls = config_class(m, cfg)
    split = "none" if len(cfg["devices"]) == 1 else cfg["split_mode"]
    o = {"source": "seed", "model": gg, "geom": m.geometry, "cls": cls, "engine": cfg["engine"], "image": cfg["image"], "split": split,
         "spec": None, "measured": meas, "ceiling": {"tg": round(c.decode_tps, 3), "pp": round(c.prefill_tps, 1)},
         "fit_ok": fit.ok, "src": src}
    if split == "tensor":
        o["overhead_ms"] = round(m.n_layers * FACTS["tensor_sync_ms_per_layer"]["value"], 2)
    print(f"{os.path.basename(gg)[:34]:34s} {cls:11s} {cfg['image']:8s} {split:6s} tg {meas['tg']:6.2f}/"
          f"{c.decode_tps:6.1f} = {meas['tg'] / c.decode_tps:.2f}  pp {meas['pp']:7.1f}/{c.prefill_tps:7.0f}"
          f" = {meas['pp'] / c.prefill_tps:.3f} fit={fit.ok} {fit.reasons}")
    return [o]


# Measured best per model on the ae-speed v1 yardstick (YARDSTICK.md): the planners rank it first (measured beats a
# physics prediction). Learned entries (ae/iterate.learn, source "learned") survive a re-seed.
FN_MTP = "candidates/hf-downloads/qwen3.8-flash-next/MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf"
Q27V31 = "candidates/hf-downloads/qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf"
MEASURED_BEST_SEEDS = [
    (FNIQ3, {"engine": "llamacpp", "image": "ae-llama", "gguf": FNIQ3, "devices": [0, 1], "split_mode": "layer",
             "tensor_split": [26, 22], "n_cpu_moe": 42, "ctx": 32768, "ubatch": 1024, "batch": 1024, "fa": True,
             "kv_type": "f16", "kv_offload": True,
             "spec": {"type": "draft-mtp", "model": FN_MTP, "n_max": 2, "bytes": 2786204800},
             "threads": 16, "no_warmup": True, "mem_limit_gb": 31, "env": {}},
     {"tg": 17.38, "tg_4k": 13.51, "pp": 194.6, "yardstick": "ae-speed-v1"},
     "043a-flashnext-ours-ncm",
     "ITERATIONS 043a: our build deea01d-ring, n-cpu-moe tiered -ts 26,22 ncm 42 + attached MTP head n=2 "
     "(17.38 short / 13.51 @4K / pp 194.6; physics predicted 104 t/s for the head-off tiered layout)"),
    (Q27V31, {"engine": "llamacpp", "image": "ae-llama", "gguf": Q27V31, "devices": [0, 1], "split_mode": "tensor",
              "tensor_split": None, "n_cpu_moe": 0, "ctx": 32768, "ubatch": 1024, "batch": 2048, "fa": True,
              "kv_type": "f16", "kv_offload": True, "spec": {"type": "draft-mtp", "n_max": 2},
              "threads": None, "no_warmup": False, "mem_limit_gb": None,
              "env": {"GGML_SYCL_DEV2DEV_MEMCPY": "2", "SYCL_ENABLE_DEFAULT_CONTEXTS": "0"}},
     {"tg": 22.38, "tg_4k": 21.61, "pp": 413.6, "yardstick": "ae-speed-v1"},
     "041a-27b-mtp-n2",
     "ITERATIONS 041a: ae-llama tensor split + built-in MTP head n=2 (22.38 short / 21.61 @4K / pp 413.6)"),
]


def measured_best_seed(old: dict) -> dict:
    from ae.store import model_key
    out = {}
    for gguf, cfg, meas, step, note in MEASURED_BEST_SEEDS:
        out[model_key(gguf)] = {"config": cfg, "measured": meas, "src": step, "label": f"{cfg['image']}/measured-best",
                                "source": "seed", "note": note}
    for k, v in (old.get("measured_best") or {}).items():
        if isinstance(v, dict) and v.get("source") == "learned":
            out[k] = v
    return out


def main():
    state = os.path.join(ROOT, "state")
    save_measured(state, {"gpus": {"renderD128": {"h2d_gbs": 26.6}, "renderD129": {"h2d_gbs": 6.9}},
                          "nvme_gbs": 1.1, "src": "strata/LOG.md H2D; bigmodel/WRITEUP-moe-prefetch.md NVMe "
                          "expert streaming 1.0-1.2 GB/s (random reads, not sequential)"})
    hw = probe(state)
    path = os.path.join(ROOT, "rules.json")
    old = Rules.load(path).data if os.path.exists(path) else {}
    rules = Rules({"version": 1, "facts": FACTS, "images": IMAGES, "engines": ENGINES,
                   "hand_tuned": {k: dict(v, cfg=dict(v["cfg"])) for k, v in HAND_TUNED.items()},
                   "observations": [o for o in old.get("observations", []) if o.get("source") != "seed"],
                   "levers": [l for l in old.get("levers", []) if l.get("source") != "seed"],
                   "buffers": old.get("buffers", []),        # learned compute buffers survive a re-seed
                   "measured_best": measured_best_seed(old)}, path)
    old_seed = [o for o in old.get("observations", []) if o.get("source") == "seed"]
    for row in SEEDS + SSD_SEEDS:
        rules.observations.extend(seed_observations(rules, hw, row, old_seed))
    for lev in LEVERS:
        rules.levers.append(dict(lev, source="seed"))
    rules.save()
    print("wrote", path)


if __name__ == "__main__":
    main()
