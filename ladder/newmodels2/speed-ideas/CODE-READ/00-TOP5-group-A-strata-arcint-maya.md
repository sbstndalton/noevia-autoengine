# CODE-READ index (code-level read of idea sources, group 2026-11-24, Sonnet research sub-agent, read-only)
Files: arcint.md, strata-hotrod.md, strata.md, strata-perf-setup.md, project-maya.md, oceanus.md, openarc.md. Clones in /srv/noevia-models/b50-scratch/code-read/ (see each file).
Central finding: our Flash-Next decode pass (~160-180 ms) is >50 % CPU-miss hand-offs and that time is LATENCY (4 threads == 16 threads, 21g), i.e. per layer-with-miss (91-92 % of layers), not per byte.
Every source that reaches ~35-50 tok/s on Flash-Next (arcint 0056/0063, Maya lane, Strata/HotRod pool+doorbell) removes exactly that hand-off cost: no scheduler split, one publish, one coordinator, 2-3 pool phases per layer.

## COMBINED RANKED TOP-5 (exact unless noted)
1. Fused per-layer CPU miss op, then in-graph doorbell. Stage A (low risk): ggml custom op per layer, pairs grouped by expert, activation quantized once, gate/up phase (RB=32 rows) + down phase (RD=128 rows) on a CAS-word pool with our rows_mr kernels
   (Maya X1, arcint M1 host half, Strata S1). Stage B: GPU publish kernel + wait kernel with uncached L1/L3 read/write hints (HotRod H1) so CPU and GPU hit-compute overlap with no sched split (arcint M1 kernels).
   Their numbers: +4..+15 % (cap 2..16 pairs), +32 % on the lowest-hit answer, +52 % mean at IQ3_XXS cap 16->64. Ours: expect +10..+40 % decode. Screen: SYCL doorbell ping-pong probe (abort if median > 30 us) + one-layer unit timing (abort if > 0.7 ms vs ~1.5 ms now).
2. OS latency screen, zero code (strata-perf-setup P3): C3 (1.05 ms exit latency) enabled, EPP balance_performance, GPU min freq 1200 MHz, ASPM default on MS02 right now. One A/B, 24 tokens; abort if not < 0.95x ms/pass. Needs root: owner/engine agent runs it.
3. Prefill: copy-engine queue (HotRod H2, -13..15 % alone) + expert ring on a second queue (arcint M3 +19.6 %) + slot loan / bigger -ub (arcint +59.8 % at 103K). Our upload is 50 % of ub512 time, 49K prompt = 286 s. Potential 172 -> 250-400 pp. Screen: first 8 ubatches only.
4. In-place host read of missed experts by the GPU MMVQ + pair order, with a measured mix share K vs CPU (arcint M2 +8.5 %/+3 %, Maya X3 mix-K auto). Needs ~28 GiB pinned host bank; GPU0 (Gen5 x8) only.
5. Config-only screens: MTP --spec-draft-n-max 3 vs 4 (arcint: width 3 beat 4 by 5.5 % on Flash-Next), threadpool --poll 100 / --cpu-strict 1 / -C P-core mask / --prio 2 with -t 4 -tb 16 (Maya X2; never tried in our notes), then HotRod H3 commit/draft overlap.
Not ranked but conditional on #1: multi-trace equal-weight seed profile (HotRod H4, +21 % mean claimed), learned-profile save at exit (Strata S2), look-ahead upload (HotRod: lead time limits).
Dropped with code-level reasons: Oceanus KV streaming, OpenArc (wrapper only), disjoint cache, stand-in experts, XMX fused dequant GEMM, KV spill, HY4_HOT pinning.
Already in our fork (checked in code): MTP KV-only rows, trimmed draft vocab, GDN cache-fold + gating fold, shared-KV GQA verify, lazy n-gram table read, Maya AVX2 rows_mr, cache adapt/seed.
