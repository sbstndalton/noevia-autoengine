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

### Step 1: profile (job 0042-0300, 2026-11-13 05:56-06:10Z, image autoengine-cache:aaad206, 015 config, host 18000 MiB)
Mix: story x1 (bench decode probe), chat x4 / code x3 (384 tokens), long x2 (3.4K-token synthetic doc, 256 tokens),
4K probe x2 (speed4k protocol, /metrics deltas). Trace 3591 decode tokens, 14 requests. Analysis: `aec-analyze`
(`state/cache/0300-profile/out/analysis.txt`, `analysis.json`, `ranking.tsv`).

| quantity | value |
|---|---|
| experts used (of 24,576) | 93.7 % |
| selections covered by the hottest 5 / 10 / 20 / 40 % | 25 / 40 / 60 / 84 % |
| per-layer entropy | 7.7-8.3 bits of 9.0 (flat routing; layer 0 flattest) |
| same-layer reuse: previous token / last 8 tokens | 36 % / 67 % |
| next-layer recall@k (co-activation table) k=10/20/40/64 | 31 / 44 / 59 / 68 % (with the previous token's set: 36 / 56 / 70 / 78 %) |
| real tier shares (counters): GPU0 / GPU1 / RAM (incl. prefetch) / NVMe | 47 / 24 / 22 / ~5 % |
| GPU0 refills | 13 per token, 423 us each (6.9 GB/s) |
| prefetch: issued reads used | 46 % (rank 0 71 %, rank 9 18 %); ~52 MB/token of reads unused |
| sink time per decode token (short/3.4K ctx): total / CPU / I/O wait / other | 45-58 / 11-19 / 11-22 / 17-24 ms |
| sink time per decode token, warm 4K probe | 97 / 30 / 24 / 43 ms |
| outside the sink (dense graph + GPU<->CPU handoffs) | ~59 ms short, ~83 ms at 4K |
| tg (profile channel on): story / mix / 4K cold / 4K warm | 9.6 / 6.4-9.4 / 6.4 / 5.5 |

Simulator check: GPU0 50.4 % / GPU1 23.6 % simulated vs 47.3 % / 24.4 % real (the simulator has no prefetch; real
RAM+prefetch 22 %, simulated RAM 16.4 % + NVMe 9.5 %).

Policy simulation, held-out (code + long, ranked/learned on bench + chat), NVMe share of accesses:
current 8.8 %; ranked static GPU1 9.5 %; RAM exclusive 7.8 %(R5-equivalent at base size); GPU tiers at the margin 7.5 %;
margin + RAM exclusive 6.5 %; RAM half-life 32 per layer 9.2 % (worse); GPU0 half-life 64: refills 13 -> 24/token
(worse). Conclusion: at 38.5 % of the experts in GPU+RAM, the adaptive tiers already sit within ~1-2 points of NVMe
share of what any policy gets on unseen prompts; capacity (margin) and prefetch accuracy are the cache levers left, and
most of the 4K decode time is outside the cache (sink "other", the dense graph and the handoffs).

### Step 2: ranking and pinning (decided by trace replay; no GPU pass spent)
Replayed the 0300 trace (3591 tokens) through `sim` with the real tier sizes; held-out split = code + long requests,
rankings/heat learned on bench + chat. NVMe share of expert accesses (lower is better), base budgets / margin budgets:

| policy (one change vs today's) | base 11/8 GiB | margin 12.75/9.75 GiB |
|---|---|---|
| today: GPU1 promote@32 per-layer quota, GPU0 decay-16 guarded, RAM count_decay2 per layer | 8.8 | 7.5 |
| GPU1 = PowerInfer-style knapsack (count x bytes) of the calibration profile, static | 9.5 | 8.5 |
| knapsack ranked on the whole trace (oracle, all requests) | 9.3 (vs 9.5 today on the same split) | - |
| RAM LRU global / ARC per layer / ARC global | 8.5 / - / - | 7.1 / 7.7 / 7.4 |
| RAM exclusive (drop the RAM copy when GPU0 takes it) | ~7.8 | 6.5 |
| RAM ARC global + exclusive / decay-32 global guarded + exclusive | - | 6.3 / 6.4 |
| RAM count_decay half-life 32 per layer (AE_RAM_HALF_LIFE=32) | 9.2 | 7.8 |
| GPU0 half-life 64 (refills 13 -> 24/token) / GPU0 min count 4 (refills -> 5/token, GPU0 hits -6 pts) | 8.8 / 7.5 | 7.7 / 7.5 |

- The knapsack-ranked pinned set loses on unseen prompts and gains only 0.2 points even as an oracle: Flash-Next's
  routing is flat (per-layer entropy 7.7-8.3 of 9 bits) and content-dependent, so the adaptive promotion already pins
  as well as a profile can. Not run on the GPU; the `AE_EXPERT_RANKING` path stays in the image, inert.
- RAM policy: exclusivity is the only lever (~1 point), and the sink's existing rule (a RAM backup of a GPU-held expert
  is the first victim) already gives it: the real run sits at ~7.9 % (5 % demand misses + 2.9 % prefetch hits) vs 8.3 %
  simulated exclusive and 9.5 % simulated inclusive. LFU/ARC/decay variants add <= 0.5 point: not built.
  `AE_RAM_HALF_LIFE` stays in the source, unbuilt (h=32 is worse).
- Capacity is the lever: GPU tiers at the 1.5 GiB/card margin cut NVMe 8.8 -> 7.5 % and GPU0 refills 13.4 -> 11.2 per token
  (step 0302, measured on the GPU).

### Correction and the clean base (0301, 2026-11-13 06:13-06:25Z)
The 0300 profile channel (sink per-layer profile + the SYCL tier's per-call event timing) slowed decode by ~35-50 %:
clean base 0301 (same config, trace off) = bench decode **10.36 t/s** (9.42 / 10.36 / 10.64), **4K probe 9.56 cold /
8.28 warm**, pp 55.3, smoke 9/10, G2 762 aligned positions vs itself. The profile's shares (CPU vs I/O wait vs other)
stand; its absolute milliseconds do not. Prefetch without the channel: 51.5 % of issued reads used (rank 0 75 % ... rank
9 20 %); GPU0 refills 15.5/token. Host load average ~24 on 24 cores during runs (other sessions' builds): every step is
bracketed by base runs (0301 before, 0303 after).

### RAM-tier retention across prefills
Each 4K prefill takes ~4.4 GB of host memory (ubatch 1024 workspace) from the RAM cache by partial reclaim (cache
4300 -> ~3100 slots); over 0301 the cache released 22.0 GB and re-read 16.6 GB from NVMe (~14 MB per decode token,
about a tenth of the NVMe traffic). Likely why the warm 4K request (8.28) is slower than the cold one (9.56).
Step 0305 measures ubatch 512 (half the prefill workspace).

### Base 0303b (07:24-07:39Z, 1 cold + 3 warm 4K probes) and the prefill/reclaim cycle
Bench decode 11.75 (11.67 / 12.12 / 11.75), pp 61.4, smoke 9/10, swap OK (pswpout 9.5k pages, container peak 0).
4K probes alternate 10.28 (cold) / 8.68 / 10.16 / 8.85 t/s (median warm 8.85, mean 9.49). Each new 4K request starts
with a host_room shrink of the RAM cache (4245 -> ~3125 slots, ~3.7 GB released) for the prefill workspace; decode then
regrows it from NVMe (~4.8 GB per request = ~1.1 s of a 13 s, 128-token decode, ~8 %). Prefill: every routed expert runs
on the CPU sink (vram_experts = 0: the SYCL tier has no prefill path, stage B); a 1024-token ubatch reads ~90 distinct
experts per layer from NVMe and ~65 from RAM (synthetic prompts route narrowly), ~13 GB per ubatch, ~13 s of a 57 s
4K prefill: prefill is CPU-bound more than NVMe-bound. The largest prefill lever is GPU prefill on the tier (stage B),
outside the cache.

### Step 3: prefetch (0304 kept: `AE_PREFETCH_HINT=nextmix`)
qwen4exp's hint ran the next router on this layer's FFN input (this layer's HC norm and gates). With hyper-connections
the next layer's router input is `hc_mix(l+1)` of the residual stream, so the hint now applies the next layer's own HC
FFN mix (norm, down/up gates) to the post-attention stream before its router (the deepseek4 pattern: pre-norm stream +
the next layer's norm). Read-only: the layer's own computation is unchanged. Sink counters (0303b -> 0304):

| | base | nextmix |
|---|---|---|
| issued prefetch reads used | 51 % | 67 % |
| used by hint rank 0 / 1 / 2 / 4 / 9 | 73 / 68 / 59 / 46 / 20 % | 94 / 89 / 83 / 70 / 29 % |
| prefetch hits / unused reads | 28.8k / 26.3k | 44.4k / 16.5k |
| bench decode / 4K warm median / pp | 11.75 / 8.85 / 61.4 | 12.04 / 9.24 / 61.8 |

Limits after nextmix (0304 report, 2.1K tokens): every novel expert the hint ranks 0-4 predicted was read and used;
ranks 5-9 left ~10k routed experts unread (declined by the read-value model or late), which would cost ~35k extra reads
at ~23 % use (~50 MB/token on a drive already near its ceiling); reads finish in time (spill 1.0 s over the run), so a
two-layer lookahead buys little. The remaining ~20 demand misses/token are mostly outside the hint's top 10.

### Confirmation pair 0306/0307 (one evalq job, back-to-back) and the tier-4 measurement
nextmix vs base: bench 12.45 -> 12.34, pp 61.8 -> 61.6, 4K paired 1.038 / 0.913 / 0.927 / 0.979 (mean 0.964); prefetch
hits 28.1k -> 43.6k, unused reads 25.9k -> 16.2k. Over both measurements the decode effect is ~0 (likely the hint's
own ~6 extra GPU kernels per layer); reverted, the source keeps it behind `AE_PREFETCH_HINT`.
Tier 4 on the same traces (token ids recorded): a token-keyed routing table predicts a layer's experts with recall@10
22-24 % (keys seen for 55-59 % of test layers by token, 15-18 % by token pair), well below the router hint: not built.

## Conclusions (b50-cache, 2026-11-13)
1. Flash-Next's routing is flat and context-dependent (93.7 % of the 24,576 experts used in 3.6K tokens, per-layer
   entropy 7.7-8.3 of 9 bits). The adaptive tiers that exist (GPU1 promotion, GPU0 decayed-count refill, RAM
   count_decay2 with backup-first eviction) already sit within ~1-2 points of NVMe share of any policy on unseen
   prompts, in a simulator that reproduces the real GPU0/GPU1 shares within 3 points. A profile knapsack for GPU1 and
   LFU/ARC/decay RAM policies do not pay (the knapsack loses on unseen prompts).
2. The NVMe is not the bottleneck at today's hit rates: GPU tiers serve 71-78 % of expert uses, RAM ~22 %, demand NVMe
   ~4-5 % (~20 misses/token); the next-layer prefetch hides much of the rest.
3. Prefetch precision can be raised a lot (rank-0 73 -> 94 %) but the gain is eaten by the hint's GPU cost.
4. What the cache cannot reach: at 4K a decode token spends roughly half its time outside the sink (dense graph,
   48 GPU<->CPU handoffs per token, GPU0 contention with the tier's calls) and much of the rest in sink overhead; prefill
   runs every expert on the CPU (the tier has no prefill path). Those are engine items (autoengine's vbatch/ssdport,
   b50-link's transport), not cache policy.
5. Run-to-run noise is dominated by host load (identical base: 10.36 t/s at load avg 24, 12.53 at load avg 3) and by the
   4K probe's request-to-request alternation (~+-10 %): steps were measured as back-to-back pairs with paired probes.
