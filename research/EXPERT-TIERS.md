# Expert tiers: hot/cold MoE expert placement over GPU0, GPU1 and RAM (branch `xtier`)

Owner goal (2026-11-18/19, LADDER.md "MoE spill order and hot experts"). Rank experts by how often they are used. The
hottest go on the main GPU, the next on the second GPU, and the rest (the coldest, which fit on neither) stay in system
RAM, where the CPU computes them. Placements move as usage shifts. Which GPU is "main" is measured, not assumed
(GPU0 Gen5 x8 at 26.6 GB/s, GPU1 Gen4 x4 at 6.9 GB/s host-to-device, ae-plan probe). Dense models are out of scope.

## 1. Base: (b) extend hotx in our llama.cpp

Survey (2026-11-19 03:50-04:05Z):

| option | what it already has | why not first |
|---|---|---|
| (a) InferSSD SYCL tier (`--ssd-*`, SSD-PORT.md) | GPU0 refill cache with heat + victims, GPU1 pinned hot set with async migration, CPU sink for misses: already three tiers | It runs as the CPU sink, whose prefill is CPU-grouped. On Flash-Next it lost to the plain n-cpu-moe path: 13.9 vs 17.4 t/s short, and prefill 50 vs 195 (ITERATIONS 040a/043a). Its orientation is fixed (refill = dev0) |
| (b) hotx (HOTX.md, merged to master 02de4c5, in the 5f60181 image, default off) | Per-layer device copies of ranked experts inside the fast `--n-cpu-moe` path (ggml MUL_MAT_ID, GPU prefill offload), the two-pass id -1 trick, budget from free VRAM after weights/KV/compute, a bitwise CPU test | Static ranking from a trace, one device per layer, no heat, no swaps |
| (c) port TokenWing's cache to SYCL | Decayed-count heat, re-rank every 8 tokens, L+1/L+2 prefetch | A new port of a whole fork. Our tree's `--moe-cache-mib` (unsloth's SLRU cache, the same idea) was measured unusable (single-threaded pageable refills, research/measured.md) |

Picked (b): it reaches a working GPU0 / GPU1 / RAM placement soonest. The per-layer device passes, the CPU pass and the
sum all exist already, so the missing pieces are a second device pass, heat, and swaps. TokenWing's ideas (decayed
counts, re-rank every 8 tokens) are re-implemented, not copied, so no TokenWing code is in the tree. If its prefetch is
ported later, its MIT notice goes with it.

## 2. Design

`AE_EXPERT_TIERS=1` turns it on (unset: no new code runs, graphs and logs are as on master). Layers whose routed experts
are all in host memory are tiered (run with `--cpu-moe`, or `--n-cpu-moe N`). The dense weights, KV and router stay
where `--fit` puts them.

- **Slots.** Each tiered layer gets `S0` expert slots on the tier-0 GPU and `S1` on the tier-1 GPU. These are device
  tensors `[ne0, ne1, S]` per expert tensor, in one buffer per tier that only the upload worker writes, plus one I32
  map per layer and tier (`expert -> slot | -1`) in a second buffer that only the main thread writes.
  - `S = budget / (tiered layers x expert bytes)`. Each layer keeps `AE_EXPERT_SPARE` (2) slots free, so a swap can
    upload before it evicts.
- **Budget** per GPU, as hotx: min(reported free, total - this context's bytes) - `AE_HOT_EXPERTS_MARGIN_MIB` (1536),
  capped by `AE_HOT_EXPERTS_MIB`.
  - New cap `AE_EXPERT_GPU_TOTAL_MIB=a,b` (per GPU, 0 = none): this process's whole use of the GPU stays under that
    total, less `AE_EXPERT_TOTAL_RESERVE_MIB` (512) for the driver and late buffers.
  - The ladder runs pass `3900,0`, so GPU0 stays inside gpu2.sh's `GPU2_GPU0_BUDGET_MIB` (4500).
- **Graph** (`build_moe_ffn`), per tiered layer:
  `experts = FFN(tier0 slots, get_rows(map0, ids)) + FFN(tier1 slots, get_rows(map1, ids)) + FFN(host tensors, cold_ids)`.
  - Every pass reads the other passes' experts as id -1, a zero row (HOTX.md). So the sum equals the single pass.
  - `cold_ids` comes from a CPU custom op (`ggml_map_custom1`). It looks up the host map and adds 1 to the heat of
    every routed expert. The heat count therefore costs nothing extra: the host pass needs the ids on the CPU anyway.
  - The device passes are expanded first, so the GPUs compute while the CPU runs its share.
- **Heat and re-rank**: `llama_context::decode` calls `tiers_step` once per batch of the default context.
  - Every `AE_EXPERT_RERANK_TOKENS` (8) tokens the heat decays by `2^(-tokens/AE_EXPERT_HALF_LIFE)` (half-life 256).
  - Each layer is then re-ranked (`llama_xtier_rerank`): tier 0 should hold the hottest `cap0`, tier 1 the next `cap1`.
  - Fills (a free slot under the cap) come first. Swaps happen only when the candidate is hotter than the coldest
    resident by more than `AE_EXPERT_HYST` (0.25).
  - Caps per re-rank: `AE_EXPERT_FILL_MAX` (512) fills and `AE_EXPERT_SWAP_MAX` (32) swaps, over all layers, starting
    at a rotating layer.
  - Promotions from tier 1 to tier 0 and demotions are both moves.
- **Swaps are asynchronous.** A worker thread reads the expert's bytes from the host tensor (or from the file when the
  host tensor is repacked: hotx's reader) and `ggml_backend_tensor_set`s them into a free slot.
  - The copy goes on the device's in-order queue. A one-byte read-back then fences it.
  - The main thread lands finished moves at the next batch: one `sched_synchronize`, then the maps flip (device map
    set, host map, state). The victim's slot becomes free.
  - Decode never waits for an upload. The copies interleave with kernels on the device queue.
  - Free slots are never mapped, so a slot being written is never read.
- **Orientation**: `AE_EXPERT_MAIN_GPU=0|1|auto` (`llama_xtier_pick_main`).
  - `auto` with `AE_PCIE_GBS=g0,g1` (probe GB/s per GPU) puts the stable hottest set (tier 0) on the slowest link. The
    faster link takes tier 1, where the heat boundary with RAM sits and most of the churn is.
  - `auto` without bandwidths: the GPU with the largest budget is main.
  - This is the brief's default heuristic. It is not validated yet (section 5).
- **Layout**: `AE_EXPERT_LAYOUT=tiers|layer`.
  - `tiers` (the default) gives every layer slots on both GPUs.
  - `layer` gives each layer slots only on the GPU that runs it (`--fit`'s split), so there are no cross-GPU activation
    copies. Each GPU's budget is spread over its own layers, and the heat still decides which experts get the slots.
  - This is the dynamic version of hotx's `AE_HOT_EXPERTS_DEVICE=layer`. It is arm F: it isolates the cost of the
    cross-GPU hops that `tiers` pays on every layer.
- **Telemetry.**
  - Startup (WARN, so the server prints it):
    - `llama_expert_tiers: <GPU>: budget ...`
    - `main GPU ... (<reason>)`
    - `tier t on <GPU>: S slots per layer (cap + spare) x L layers, MiB`
    - the settings line
  - Every `AE_EXPERT_REPORT_TOKENS` (4096): `report tokens= routes tier0=% tier1=% host=% resident ... moves queued/landed/failed in_queue uploaded= MiB in s`.
  - `AE_EXPERT_DUMP=path` writes the decayed heat as a hot.tsv ranking at each report. A static hotx pin
    (`AE_HOT_EXPERTS`) can read that file, and `AE_HOT_EXPERTS` also seeds the tiers' heat when both are set.
- **Errors** (bad env value, allocation failure, an unsupported op): `llama_hot_experts: <reason>; hot-expert pin disabled`.
  The context then runs without tiers. A failed upload is cancelled (logged) and its slot returned.
- **Not done yet**: router lookahead prefetch for L+1/L+2, and a re-split of the slot counts across layers, which
  are fixed at creation.

Files: `src/llama-hot-experts-plan.{h,cpp}` (model-free: state, re-rank, landing/cancel, cold-ids op body, main-GPU
pick, list parser), `src/llama-hot-experts.{h,cpp}` (creation, worker, `tiers_step`, the custom op), `src/llama-graph.cpp`
(the passes), `src/llama-context.cpp` (the per-batch hook, node budget), `tests/test-hot-experts.cpp`.

## 3. Build and image

- `engine/build-xtier-lib.sh` builds only `libllama.so` with g++ on the N5 (`n5run --pull`; the N5 has no oneAPI),
  plus the CPU test. It uses the same libllama switches as kvhot (`LLAMA_SSD_STORE`, `LLAMA_AE_VERIFY_BATCH`).
- `engine/images/xtier.Dockerfile` is a copy-only layer over `autoengine-llama:5f60181-master`.
  - Image `autoengine-llama:5f60181-xtier-a`, sha256:ab0ab37acdac, rebuilt 2026-11-19 05:41Z on MS02 (docker build of
    the copy layer only), from commit `xtier` HEAD.
  - ABI check: every `ggml*`/`gguf*` symbol the new lib needs is exported by the image's ggml. The image's
    libllama-common / libllama-server-impl need nothing the old lib had and the new one lacks.
- Nothing was compiled on MS02. The production image is untouched.

## 4. Correctness

- `test-hot-experts` (CPU, N5, 2026-11-19 04:13Z): all checks passed. It covers:
  - the existing 36 two-pass cases (bitwise) and the 6 CPU_REPACK cases;
  - **new**: 36 three-pass cases (tier 0 + tier 1 at shuffled slots with garbage in the spare slots, host via the custom
    op) across f32, q8_0 and q4_0/iq4_nl, T = 1/3/37, with tier splits 4/9/19, 1/30/1, 31/1/0 and 16/16/0. All are
    **bitwise identical** to the single pass, and the heat counts every route once;
  - **new**: the re-rank planner (fills, hysteresis, swap victim choice, a demoted expert re-entering tier 1,
    promotion tier 1 -> 0 freeing its slot, cancel, the max_swap cap, slot accounting), the cold-ids op body and the
    main-GPU choice.
- On the GPU (pending, queued, section 5):
  - arm O is the same `--cpu-moe` layout with the flag off. Its temperature-0 answers are compared with C/D/B and with A
    (`xtier-summary.py`).
  - Expect token-identical output or late divergence. A tier pass runs the expert on the SYCL MMVQ kernels where flag
    off runs it on the CPU: different rounding, the same weights. The same caveat applies to arm A vs O.
  - test-backend-ops is not needed: no new kernels. The device passes are the existing MUL_MAT_ID/GET_ROWS that hotx's
    `hot_supported` checks per layer at creation.

## 5. Measurement (queued; nothing measured yet)

At 04:12Z both cards were busy with evalq 0580ap, the Gemma-31B P1 run. It started at 03:01Z with an estimate of 260
min, so it ends about 07:20Z. The arms are queued at the front, right after it. The running job is not touched.

Model: Qwen3.6-35B-A3B Q8_0 (37.8 GB; 40 layers x 256 experts, 8 used; 3.3 MiB per expert over up/gate/down). It
really spills: the ladder's plain fit (conf `ladder-qwen36-35b-q8-2gpu`, 2026-11-18) gave 32.8 / 32.1 / 31.1 t/s decode
at 1K / 4K / 14K and prefill ~390-405 t/s.

`engine/bench/xtier-arm.sh ARM PASS` runs one arm through the gpu2.sh conventions. Each arm:
- sources gpu2.sh (`gpu2_args` refuses unless production is healthy, sets `-sm layer --fit-target`), and `gpu2_watch`
  guards the run (GPU0 <= 4500 MiB, production unchanged);
- refuses starts 09:05-09:25Z and drops the GGUF's page cache first (`posix_fadvise DONTNEED`);
- warms up (the ladder's "Say hi", then a 1K prompt + 256 decode tokens for the tiers to fill);
- runs `stream-timing.py --full-answers` (1K/4K/14K x 3, temperature 0);
- writes to `engine/bench/xtier-results/ARM-PASS/`.

All arms use image `5f60181-xtier-a`, so A and O are bit-for-bit the master engine with the flag off.

| job | arm | config |
|---|---|---|
| 0580ap1a | D pass 1 | `--cpu-moe`, tiers, `AE_EXPERT_MAIN_GPU=1` (the heuristic's pick); dumps heat -> ranking for B |
| 0580ap1b | O pass 1 | `--cpu-moe`, flag off (correctness reference) |
| 0580ap1c | A pass 1 | ladder conf as is: plain `--fit` layer split |
| 0580ap1d | B pass 1 | `--cpu-moe` + hotx static pin on GPU1 (`AE_HOT_EXPERTS=heat-d-1.tsv`, `AE_HOT_EXPERTS_DEVICE=1`) |
| 0580ap1e | C pass 1 | `--cpu-moe`, tiers, `AE_EXPERT_MAIN_GPU=0` |
| 0580ap1e2 | F pass 1 | `--cpu-moe`, tiers, `AE_EXPERT_LAYOUT=layer` |
| 0580ap1f-i2 | D, A, B, C, F pass 2 | the same |
| 0580ap1j | summary | `xtier-summary.py` -> `engine/bench/xtier-results/SUMMARY.md` (medians, mean of passes, % vs A, same-output check, tier log lines) |

The arms after D pass 1 (except A and O) run only if D pass 1 produced results, since D pass 1 is the first GPU run of
the code. Otherwise they skip in seconds and leave the GPUs to the queue.

Tier arms: `AE_EXPERT_GPU_TOTAL_MIB=3900,0 AE_PCIE_GBS=26.6,6.9 AE_EXPERT_REPORT_TOKENS=2048`. All other settings are
the defaults above.

Adoption rule: at least 3% faster than A (beyond noise) with matching outputs. Only then do the orientation rule
(C vs D) and the planner change go into ae-plan.

What to expect, before measuring:
- Plain fit puts ~44% of the expert bytes on the GPUs as whole layers, so ~44% of routes run there.
- The tiers put about 10 slots/layer on GPU0 (its 4.5 GB share less the dense layers fit puts there) and ~90 on GPU1.
  That is ~100 of 256 experts per layer, chosen by heat, so on a skewed model well over half the routes run on a GPU.
- Costs: per layer, 2 extra device passes, cross-device activation copies (the layer's GPU -> the other GPU), and a
  `sched_synchronize` per landed batch. These can eat the gain; that is what the ABAB decides.
- Prefill in both A and the tiers uploads the CPU experts a ubatch uses (scheduler offload, GPU0's link). The tiers
  upload only the cold ones.

## 6. Results (pass 1, 2026-11-19 05:06-06:00Z; pass 2 queued)

### First GPU run: garbage, two fixes

D pass 1 (05:07Z) gave garbage ("3333...") as soon as the uploads landed. A probe (`engine/bench/xtier-debug.sh`,
evalq 0580ap1b2) isolated it:
- flag off: correct;
- tiers with no uploads (`AE_EXPERT_FILL_MAX=0 AE_EXPERT_SWAP_MAX=0`): correct, so the three-pass graph, the custom op
  and id -1 are fine on SYCL;
- every variant with uploads: garbage.

Cause: ggml-sycl reorders Q8_0 MoE weights in place, into a per-expert SoA layout (`reorder_qw_q8_0_moe`), at their
first MUL_MAT_ID, and marks it in `tensor->extra`. Slots uploaded later in the file layout were misread. The static
hotx pin never hits this, because it copies everything before the first use.

1. d7909bc4: drop the extra of the slot tensors, so they keep the plain layout. Correct, but slow: 22.6 t/s with 82%
   of routes on the GPUs (results kept in `xtier-results/d-1-plainlayout`).
2. 0e75999b: Q8_0 slots keep the reorder, and the worker uploads in the reordered layout. It reads the flag byte of
   `ggml_tensor_extra_gpu`: offset 48 + 48x8 pointers, from ggml-sycl.h / presets.hpp. An unknown value cancels the
   move. Other types still drop the extra. Probe 3: correct. All numbers below are on this build.

### ABAB pass 1

Qwen3.6-35B-A3B Q8_0, both B50s, cold page cache, ladder stream-timing, medians of 3, decode t/s:

| arm | decode 1K | 4K | 14K | prefill t/s | vs A (decode 1K / 4K / 14K, prefill) |
|---|---|---|---|---|---|
| A plain `--fit` layer split | 32.89 | 32.49 | 31.37 | 461 | - |
| B hotx static pin on GPU1 (13.0 GB, ranking = D's heat) | 32.19 | 32.02 | 30.60 | 257 | -2.1 / -1.5 / -2.4 %, -44 % |
| C tiers, main = GPU0 (fast link; 11 resident/layer), second = GPU1 (100/layer) | 32.32 | 31.33 | 30.07 | 191 | -1.7 / -3.6 / -4.1 %, -59 % |
| D tiers, main = GPU1 (slow link; 100/layer), second = GPU0 (11/layer) | 30.77 | 29.98 | 28.27 | 236 | -6.4 / -7.7 / -9.9 %, -49 % |
| F tiers, `AE_EXPERT_LAYOUT=layer` (each layer only on its own GPU, no cross-GPU hops) | 31.89 | 30.55 | 29.90 | 370 | -3.0 / -6.0 / -4.7 %, -20 % |
| O `--cpu-moe`, flag off (all experts on the CPU) | 26.52 | 26.31 | 25.64 | 290 | -19 %, -37 % |

- Placement works. 77% of routes run on the GPUs (C: tier 0 19.2%, tier 1 56.0%, host 24.8%; D: tier 0 73.5%, tier 1
  3.6%, host 22.9%). Plain fit runs about 44% there. ~11,700 moves over 60K tokens, 36 GB uploaded in ~14 s of worker
  time, no failed move.
- It is still slower than A on decode, and much slower on prefill:
  - Decode: each tiered layer pays two device passes, the cross-GPU activation hops and a CPU pass. Fit's whole layers
    pay none of these.
  - Prefill: `--cpu-moe` makes the scheduler upload the used experts of all 40 layers per ubatch, against 22 layers for
    A.
- Orientation, measured: C (hottest on the fast-link GPU0) beats D by 4-6% on decode. That contradicts the brief's
  default heuristic, which is what `auto` implements today (slow link = main).
- Outputs at temperature 0: every answer is coherent (status ok). They are not token-identical to O. They diverge
  after 50-480 characters, as A vs O does too (4/9 identical): the GPU and CPU kernels round differently on the same
  weights. Full list in `xtier-results/SUMMARY.md`.

**Decision (pass 1): not adopted.** No tier arm is >= 3% faster than A; all are slower. Stays default off. ae-plan is
not changed. F (no cross-GPU hops) has the best prefill of the tier arms (370) but is still below A. Pass 2 is trimmed to A, C
and F (evalq 0580ap1g, 0580ap1i, 0580ap1i2; D-2 and B-2 were moved to evals/cancelled, since the decision does not
hang on them). The summary job 0580ap1j then rewrites `xtier-results/SUMMARY.md`.

### Next steps

1. Read SUMMARY.md after pass 2. If C stays ahead of D, flip `auto` to "fast link = main" in `llama_xtier_pick_main`
   and its test.
2. The likely way to beat A: keep fit's whole GPU layers, and tier only the RAM layers. That means `--n-cpu-moe N`
   instead of `--cpu-moe`, with the tier budget = what fit leaves. Prefill then stays at A's 22 offloaded layers, and
   decode gains only where A runs on the CPU.
   - Arm G: `-ot` for the layers fit spills plus `AE_EXPERT_LAYOUT=layer`.
3. A merged device pass (one MUL_MAT_ID over both tiers when they share a GPU) would cut the per-layer overhead.
4. Only after an arm wins: ae-plan orientation rule, cargo test on the N5.
