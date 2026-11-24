# COUNCIL-50TPS SYNTHESIS (manager, 2026-11-24) — Opus + Fable + Neon, read-only, no runs
Sources: opus.md, fable.md, neon.md in this folder. Figures are the members' arithmetic on logged results.

## Verdict (all three agree)
- 50 tok/s EXACT on 2x B50 (262K f16 KV) is not reachable: fixed non-expert VRAM ~17.1 GiB leaves ~13.2 GiB; experts are ~40 GiB (IQ3_XXS), 32.5 (IQ2_XS), 29 (IQ2_XXS), 24.6 (IQ1_M): none fit.
- Realistic exact: Opus 32-37 (40 after hard kernels), Fable 30-32 (stretch 35-38), Neon 40-45 ceiling. Plan for 30-35 first.
- 50+ needs: (a) lossy opt-in (hc_* BF16->Q8_0 + IQ2_XS/XXS: ~47-53) or (b) hardware: 2x B60 24 GiB / 2x B70 32 GiB (exact 55-70). Owner decision.
## Yardstick (Opus + Fable): real cost/pass = 3.59 tok / 25.28 = 142 ms (verify 124.6 + draft 14.8 + ~3). 50 tok/s needs ~72 ms/pass. 64-token runs are noise (accepted len swings 3.16-3.75; same config 131-138 ms/pass). From now: >=256 decode tokens, 3 repeats, compare kernels on fixed-row verify ms, early abort on >=8 equal-width passes, ONE exactness reference + logit-margin check.
## Pass budget (25k): gpu_wait 70.2 ms (60%), cpu 22.0, launch 18.5 (49 CPU splits, 99% miss-layer rate), draft 14.8. GPUs only ~35-40% of 224 GB/s: latency/serialisation, not bandwidth.
## Agreed order of work
1. Per-op GPU time split of one rows=5 pass at 49K (GGML_SYCL_OP_PROF=1 + quant-keyed GGML_CPU_OP_PROF): Fable's decisive measurement (non-expert GPU >=40 ms => ~30 ceiling; <20 ms => 35+).
2. 27B 194K cold-KV: CPU f16 attention reads only ~15 GB/s and runs AFTER the GPU (163 ms of 244). Fix: GGML_CPU_FA_F16_FAST_DECODE (26f), dynamic P/E chunking, real GPU||CPU overlap, HOT_CELLS up to ~180K. Target 15-19 tok/s (members 12-20).
3. Flash-Next doorbell + fused per-layer CPU miss tier (arcint/XeStrata/Maya): probe 200 round-trips first (abort above 30 us), 1-layer unit test (<0.7 ms), then 49K screen. Est -28..-42 ms (Neon), 30-33 tok/s (Fable).
4. SYCL graph/command-list capture + draft-step graph + rows=2 realloc fix (after 3 removes CPU splits): -6..-12 ms.
5. One-off IQ3_XXS quality check vs 4-bit reference at >=49K (no quality gate beyond needle recall today).
## Disagreement
- DECODE_FRAC / "23% GPU, 115 ms": Neon keeps it (-9.5..-12), Opus lists the 26a/26d bug (9.35 / 7.56 tok/s), Fable says it is an acceptance artefact (tok/s flat 22-25 across the cache sweep). Rule: do not chase it until re-measured with >=256 tokens x3; subsumed by item 3.
## Stop / defer
Config sweeps; bigger cache / kv_stream for Flash-Next (slower decode); expert-parallel across the 2 B50 (more syncs); router lookahead (defer); keep/drop on one 64-token run for deltas <8%; quoting 53.8 / 55-72 / 104 as targets (not like-for-like).
## Lossy opt-in only (flag, off by default): hc_* BF16->Q8_0 (-5..-9 ms, 0.6-0.7% RMSE), IQ2 expert quant.
## Owner decisions open: (1) OS latency screen on MS02 (idle states/EPP/ASPM, root, production host): approve? (2) hardware (B70/B60) vs lossy quant for 50+.
