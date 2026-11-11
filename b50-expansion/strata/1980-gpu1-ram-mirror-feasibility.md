# Feasibility: a RAM expert mirror for the later layer-split stage (engine issue #1980) on 2x Arc Pro B50

Status: study only, no source change. Strata dbb2d16, `sycl/`.

## Problem
With `--stream-experts` and `STRATA_VERIFY_NO_HOST=1` (required on xe), every expert must be in VRAM or in the
pinned RAM mirror. The mirror covers stage 0 only, so stage 1 (GPU1) must hold **all** of its layers' experts. On
2x B50 that fixes the split by GPU1's slot count: IQ2_XS 36/12, IQ3_S 41/7 (39 refused: 775 experts short; 40 refused too)
`--layer-split auto` (K=25 for IQ2_XS) is refused.

## Root cause (code)
1. `generate.cpp:5268-5335`: the mirror candidate list stops at `mirror_end = split_at[0]` on purpose (#1054/#1440):
   the pinned chunks are `sycl::malloc_host(..., dpct::get_in_order_queue())`, i.e. bound to GPU0's context, and the
   later stages' caches do not exist yet when the mirror is built.
2. dpct's `device_ext` makes one `sycl::context` per device (`dpct/device.hpp:471-476`), so GPU0's host USM is not
   guaranteed valid on GPU1 (Level Zero host allocations are context-scoped). Reusing the same chunks from GPU1 would be
   undefined behaviour (likely a CAT fault = card lost).
3. `verify_kernels.dp.cpp:2443-2462`: the device plan knows ONE mirror table (`g_mirror_res/g_mirror_table` globals,
   `in_mirror_table()` limits it to the table it was set for). A later stage's `d_res` slice never gets a mirror address.
4. `GgufExpertSource` keeps one set of `mirror_chunks_`, one `pinned()/device_alias()` per (layer, expert).
5. The prompt path (stager / `Prefill` streaming of misses) also assumes stage-0-only aliases.

## Change it would need
- Build the stage-1 mirror after stage 1's cache is filled (around generate.cpp:5430), from stage 1's misses, with
  `malloc_host` on stage 1's queue/context (a second mirror chunk set: per-device aliases in GgufExpertSource).
- A per-stage mirror table on each device and a small registry (2-4 entries) in place of the single
  `g_mirror_*` globals, keyed by the stage's `d_res` base; call `resident_plan_set_mirror` per stage in both serve
  (7489) and one-shot (13106) paths.
- Count later-stage misses as covered in the REFUSED check (5436-5450) only when mirrored.
- Prefill: stage 1's miss streaming must take its own aliases (or stay on the stager's pageable path).
- STRATA_MIRROR_MIB split between stages.
Estimate: 150-300 lines over generate.cpp, gguf_expert_source.{hpp,cpp}, verify_kernels.dp.cpp, prefill; plus
validation (bit-exact vs current split on the same text, VERIFY_ALL_SLOTS, long runs) because a wrong alias loses the card.

## Is it worth it here?
- What it buys: a free split choice. Today GPU1 spends its 7.6 GiB holding every expert of layers 41-47, including
  cold ones; with a mirror it could hold only the hottest experts of more layers. Measured VRAM hit rate is 55-65%
  (IQ3_S) / 64-79% (IQ2_XS); the misses are read over PCIe.
- What it costs: GPU1's misses go over PCIe 4.0 x4 (6.8 GB/s measured) instead of 26.6 GB/s on GPU0. Moving a layer
  from GPU0 to GPU1 moves its misses to a link 4x slower. The total VRAM for experts does not grow (both cards are full
  today), only which experts are cached changes.
- Pipeline windows (+25% decode) already overlap the two stages; the bottleneck is GPU0's miss traffic.
- Expected gain: small and uncertain (a few % at best; could be negative because of the x4 link). The cheaper lever is
  the slot (PCIe 5.0 x8 for GPU1 in hardware) or a better profile.
Recommendation: do not patch now. Revisit if GPU1 gets an x8 link; then test `--layer-split 30-34` with the patch.
