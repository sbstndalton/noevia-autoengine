# Flash-Next SSD hot-expert cache (b50-cache, branch `cache`)

Owner plan item 3, Phase 1 target: Qwen3.8-Flash-Next UD-Q4_K_XL (111 GB, qwen4exp, 48 layers x 512 experts, 10 active)
>= 10 t/s at 4K at the same quality. Engine: InferSSD fork + our SYCL tier (`engine/inferssd`, SYCL-TIER.md), tiers GPU1
pinned (PCIe 4.0 x4) / GPU0 refill (PCIe 5.0 x8) / RAM cache / NVMe (Micron P310, ~4.45 GB/s ceiling).

## Code (all new code Rust, MIT: `rust/expert-cache`)
- `trace`: decode routing trace, C ABI `aec_trace_begin/route/prefill/flush`, called from the sink next to its MRC
  observer (`cpu-sink.cpp`), its prefill entry (`cpu-prefill.cpp`), phase begin and destroy. Enabled only by
  `AE_EXPERT_TRACE=<file>`; otherwise one relaxed atomic load per call.
- `rank`: profile ranking (value = selection count x expert bytes; one tier stride, so a tier's knapsack is its top N),
  C ABI `aec_rank_size/of/at`, loaded from `AE_EXPERT_RANKING=<tsv>`.
- `sim` + `aec-analyze`: skew, temporal reuse, next-layer predictability, a tier simulator (GPU1 pinned, GPU0 refill,
  RAM, NVMe) replaying a trace under a policy, the sink profile per token, and the ranking output.
- C++ wiring (minimal): `ggml-cpu/ssd/ae-expert-cache.h` (ABI, no-ops without `GGML_AE_EXPERT_CACHE`),
  CMake option `GGML_AE_EXPERT_CACHE_LIB` (the staticlib, linked into ggml-cpu), 5 call sites in the sink, and in
  `ggml-sycl/ssd/sycl-tier.cpp` the ranked pinned promotion (`dlsym` of `aec_rank_*`, inert without a ranking).
- Harness (offline, stdlib Python like `ae/`): `tools/cache-profile.py` (one guarded evalq run: trace, sink profile, prompt
  mix, 4K probe), `tools/cache-gate.py` (step verdict with re-aligned G2).

## Facts read from the code (before any change)
- RAM cache: production policy `count_decay2` (decayed count, half-life 2 tokens), uniform slots per layer, partial
  reclaim (so explicit per-layer quotas are refused); GPU hits never reach it (its heat counts GPU misses only).
- GPU0 refill (slot table): one global pool, decayed count half-life 16 tokens, a miss replaces its victim only when its
  count x saving beats the victim's (minimum count 2.5 before the savings are measured).
- GPU1 pinned: promotion after 32 warm-up decode tokens, per-layer quota (pinned slots / 48), decayed-count rank in the
  layer, from misses (sink payload) and hot GPU0 hits (async migration); never evicted.
- No GPU preload: the SYCL tier has no `elastic` ABI, so the sink's load-time preload fills no GPU slot; prefill runs every
  expert on the CPU and never warms the GPU tiers (stage B gap).
- Next-layer prefetch: qwen4exp already emits the hint (next router on this layer's input, no next-layer norm);
  `prefetch.depth` 64; reads into RAM slots when the read pays.

## Measurements
(filled in per step; every step also has a line in ITERATIONS.md and b50-lead.STATUS.md)
