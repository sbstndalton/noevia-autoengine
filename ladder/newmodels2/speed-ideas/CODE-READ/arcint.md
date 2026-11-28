# CODE-READ: arcint (marfrit/arcint @ b6e2b50, 2026-11-22, Apache-2.0)
Read: docs/concepts.md (sections 4-9 + "Tried and not adopted"), docs/llama-engine.md (Flash-Next, MTP), and the patch text of
contrib/llama.cpp/patches/0000-03-expert-cache-and-bank.patch (the doorbell host code and the two OpenCL kernels, read line by line).
Clone: /srv/noevia-models/b50-scratch/code-read/arcint. Our fork checked: ~/noevia-work/wt/speed-ideas-5/engine/llama (85ba891d).

READ THIS FIRST: the 53.8 tok/s @4k figure is a 32 GB B70 with ~25 GB of expert slots and (quant not stated next to the number; the
documented unit is IQ3_S/IQ2_XS); it is NOT our setup. What transfers is the mechanism list, not the headline. Their gain
numbers below are all "measured-here" on a B60 (24 GB, one card) with Flash-Next, hit rate ~75-90%, similar to our 77-80%.

## M1. In-graph doorbell tier: the CPU computes missed experts while the card computes hits (patch 0056/0063)  <-- biggest
(1) Code. ggml/src/ggml-opencl/ggml-opencl-miss-cpu.cpp (+ host part inside ggml-opencl.cpp, in 0000-03 patch lines ~905-1330):
 - kernel_miss_publish (OpenCL C, runs on the GPU queue right after the router): one lane scans the layer's combined ids
   (id < n_slots = VRAM slot, id >= n_slots = host-bank row), takes the first GGML_OPENCL_CPU_MISS_MAX (=64) missed (token,expert)
   pairs, writes their pair index + bank row into host USM (pub[16..]), sets ids[p] = -1 so the card's gate/up/down skip them,
   copies the activation x (n_x floats) into pub+512, release-fences and atomic-stores the sequence number to pub[0].
 - Coordinator thread (ggml_cl_miss_coordinator): one thread, FIFO of layers (ring of 256 jobs), spins with _mm_pause on pub[0] >= seq
   (30 s hang guard = abort, not a latency bound), then ggml_cl_miss_compute(job).
 - ggml_cl_miss_compute: groups pairs by expert (so one expert is decoded once for all verify tokens that missed it), quantizes the
   activation once per token per projection type (ggml_cl_miss_cpu_quant), then TWO pool runs: run(ng*tg*2) for gate+up with
   RB=32 rows per task, clamped SwiGLU on the host, quantize h, run(ng*td) for down with RD=128 rows per task. Rows kernels are
   Strata's multi-token AVX2 rows (iq_avx2 / q2_avx2; IQ2_XS/IQ3_XXS/IQ3_S/IQ4_NL added in 0063): 2.5-2.9x ggml-cpu's dots at 4 tokens.
   Results go to back+256 (float rows), done flag back[16]=seq (release).
 - kernel_miss_wait (GPU, enqueued after the card's three projections): ONE work-item spins on back[16] >= seq using
   __builtin_IB_lsc_load_global_uint(..., L1UC_L3UC) (uncached L1+L3 load: the ONLY load the B60 was seen to read a host write with),
   bounded by `limit` polls; on timeout writes NaN into the output so a lost call can never become a right token; else copies the
   CPU rows into y[flat_pair].
 - Pool: ggml_cl_miss_pool: one 64-bit word epoch(24)|count(20)|next(20) claimed by CAS (a late worker cannot claim from the next
   batch), workers spin 200k pauses then sleep 50 us. Same protocol as Strata pool.hpp (see strata.md).
(2) Ours: ABSENT. Our CPU misses run as ggml scheduler CPU splits: llama-graph.cpp build_moe_cache_slots/get_cpu_map builds a second
 mul_mat_id x3 + glu + add chain on backend_cpu per layer (49 cpu_splits per pass). RESULT-neon 21f timeline @194K: wall 168-183 ms =
 cpu 86-100 (49 splits) + gpu_wait 57-61 + launch 14; 21g: -t 4 equals -t 16 (cpu time ~75-80 ms "does not shrink with 4x threads"
 => latency, not bytes; ~232 missed reads/pass ~400 MB would be ~5 ms at RAM bandwidth). We already have the arithmetic: speed-r5-p
 (1de4d4fb) ported Maya's AVX2 rows_mr for 7 quants, bitwise-exact test (test-moe-cpu-mr). What we lack is the DISPATCH design:
 one publish, one coordinator, 2 pool runs per layer, no ggml split, no per-op barriers, no scheduler D2H/H2D copies.
(3) Port. SYCL (not OpenCL): (a) publish = a small sycl kernel appended after the router node in the moe-cache graph builder
 (llama-graph.cpp build_moe_cache_slots; ids tensor already exists as slot_map with NEG_SLOT -1 support, e4de14b1), payload stores with
 annotated_ptr write_hint uncached L1+L3 (HotRod sycl_doorbell.hpp sys_store_mapped); (b) wait = kernel with sys_load (uncached L1/L3
 read hint, acquire fence) + bounded spin + NaN poison; (c) host: new file ggml/src/ggml-sycl/miss-cpu.cpp = coordinator + pool(CAS word)
 + fused compute calling our rows_mr kernels (GGML_CPU_MMID_MAYA) with the pair grouping above; pub/back in sycl::malloc_host.
 Keep the existing sched CPU-split path behind an env switch for A/B.
(4) Exactness. The CPU rows are the same bitwise-exact kernels; the partition (which pairs go to CPU) changes (first-N missed pairs vs
 our host LRU plan), so near-tie flips like 21e/21g are possible: judge vs 9a9617000341 plus several arms, as already done.
(5) Their number: decode +4.2/+8.5/+11.3/+15.2 % at CPU cap 2/4/8/16 pairs (IQ2_XS, B60, hit 78-94 %), +32 % on the lowest-hit answer; IQ3_XXS
 20.7/26.2/28.9/18.7/21.2/18.5 -> 33.9/37.5/37.3/33.5/30.6/30.9 (+52 % mean) with cap 16->64 (0063: 33.85 -> 37.93). Bound for us: if the
 49 CPU splits' latency (~75 ms) drops to ~2 pool runs/layer of ~0.3-0.5 ms, 170 ms/pass -> ~110-130 ms (+30-50 % tok/s at equal
 acceptance). Honest range: +10..+40 %.
(6) Screen at 49K (no model): SYCL ping-pong probe on one B50: kernel publishes seq via uncached store, host thread spins and acks, kernel
 polls via uncached load; 200 round trips. ABORT if median > 30 us or any poll hits its bound (HotRod measured 2.4 us on B60 with the
 hint vs 263 ms with plain atomic load). Then model screen: arm ON vs OFF, 49152-1, first 24 tokens, abort if ms/pass not < 0.93x of OFF.

## M2. Missed experts read IN PLACE from the USM host bank + pair order (patch 0022)
(1) kernel_moe_pair_perm in ggml/src/ggml-opencl/kernels/mul_mv_iq_q8_1.cl + dispatch in ggml-opencl.cpp. The expert matvec takes, per
 (token,expert) pair, a combined id: < n_slots -> pointer into the VRAM slot tensor; >= n_slots -> pointer into the pinned host bank (a
 sycl::malloc_host-style USM pointer passed as kernel argument, zero-copy; cl_mem over host memory would be migrated, pointers are not).
 A permutation computed once per layer (3 projections share it) puts pairs that read over the link FIRST so long reads start early.
(2) Ours: ABSENT. Our misses are either uploaded to a slot (copy callback, 1 ms/pass, but slot churn + sync) or CPU. No GPU in-kernel host read.
(3) Port: expert MMVQ kernels (ggml_sycl_mul_mat_id_mmvq_fused) take a per-expert pointer table; add host-bank pointers for non-slot ids;
 pin the host expert copy (our bank is ordinary RAM; 28 GiB IQ3_XXS pinned of 61 GB RAM is the cost; test malloc_host of that size first:
 HotRod notes one malloc_host > a few GB failed on an A750 but 22 GiB worked on B70/xe).
(4) Exact: same kernel arithmetic, only the source address differs. (5) arcint: direct read 26.0 -> 28.2 t/s (+8.5 %), pair order 29.8 -> 30.7 (+3 %).
 For us it is a THIRD resource (GPU0 PCIe Gen5 x8 ~25 GB/s) to take misses off the CPU; GPU1 is Gen4 x4 6.9 GB/s so only GPU0 layers.
(6) Screen: count missed bytes per pass on GPU0 layers (counters r5-p exist); abort if < 60 MB/pass (then 25 GB/s link would only save ~2 ms).

## M3. Prefill: bank tensor ring on a second queue (0032), dispatch by token count (0043/0044), slot loan (0068), reserve-cells (0052)
(1) ggml_cl_bank_stream / struct bank_stream_state: copies each bank tensor WHOLE on a second in-order queue into a ring of VRAM slots,
 ring-1 tensors ahead of the GEMM; GEMM waits the copy event, copy waits the GEMM that last read its slot (ring 4 = 4x187 MiB); order learned
 on the first prefill graph. Token-count dispatch: matvec < 64 tokens, gather < 256, whole-tensor stream >= 256. Slot loan (src/llama-expert-cache.cpp
 extend_lend/lend_undo): lend the cache's tail slots to a long prompt so the ubatch can be 8192, refill from the lend bank by region copies
 (0.5 s) and verify byte-for-byte after.
(2) Ours: our prefill anatomy (RESULT-neon 18c2, ub512): upload 1841 ms (50 %, 16.53 GB/ubatch over PCIe) + launch 906 (24.6 %) + gpu_wait 761 + d2d 161
 per ubatch => the upload is ON the critical path, not overlapped; ub1024 gave +21.9 % pp (141 -> 172) but VRAM pushes 1 layer to CPU.
 49,152 tokens at 172 pp = 286 s.
(3) Port: (a) async ring of copy_experts on a dedicated queue (ideally copy-engine ordinal, see strata-hotrod.md H2) with events;
 (b) loan = release/shrink LLAMA_MOE_CACHE_DEV_MIB during prefill, enlarge -ub to 2048-4096, restore + re-seed after (seed code exists:
 LLAMA_MOE_CACHE_SEED, sorted coalesced seed); (c) n_kv_reserve: reserve compute buffers for min(cache,N) cells (our fused LIGHTNING_INDEXER avoids their
 indexer-score tensors, so the ReLU-in-place part does not apply).
(4) Exact (same bytes, same kernels; larger ub moves GEMM tiling => verify first-token logits hash as we do).
(5) arcint: ring 416 -> 498 pp (+19.6 %, copy engine 2 -> 88 % busy); loan: 103,638-token prompt 217.7 -> 347.9 (+59.8 %), 18.8k +11..+18 %.
 Our potential at 49K: upload hidden behind ~1.8 s compute => up to -45 % ubatch time; larger ub amortizes launch (24.6 %) too: 172 -> 250-400 pp.
(6) Screen: prefill-only job (n_predict 1), 49152 prompt, STOP after the first 8 ubatches; arms ub2048/ub4096 with DEV_MIB reduced; abort if pp < 1.10x of ub1024.

## M4. Items we ALREADY have (checked in our fork, do not port)
 - MTP head KV-only for prompt rows (0080): LLAMA_QWEN35_MTP_KV_ONLY (llama-context.cpp:1041, qwen35.cpp:525).
 - Trimmed draft vocabulary (arcint 40,960-row slice, +2.9 % Flash-Next): LLAMA_MTP_DRAFT_VOCAB (llama-model.cpp:2222).
 - GDN snapshot-into-cache fold (0050) and gating fold (0051): ggml-sycl.cpp:7348 ported from ggml_cuda_try_gdn_cache_fusion; fusion.cpp:317 delta-net alpha gate.
 - Shared-KV GQA verify kernel (0016/0018): our fattn-dpas SHARED_KV (dropped at 49K, kept at 214K +1.8 %). GDN column-blocked kernel (GDN_COLS).
 - Lazy MADV_RANDOM read of the 27 GiB n-gram table: "lazy read enabled" in log. Expert cache adapt/hit telemetry, warm-seed, profile.
 - Fused launches (0049) partly (fusion.cpp). Staged graph inputs ring (0047): not checked, see M6.

## M5. Rejected/neutral by arcint with the reference mechanism tested (skip for the same reasons)
 grouped decode-once expert matvec in verify (30.5 -> 29.5, slower; matches our GLU_GROUPED drop), LFRU cache policy (+1.6 %/-2.1 %), staging every graph input above 4 MiB
 (-2.2 %), cost-aware draft width on Flash-Next (-2.6 %), widths 4/5 vs 3 (-5.5/-8.4 %), int8 QK^T over q8_0 (-25 %), DFlash2 (-8 % at 4k, -33 % at 130k; our r5-c agrees),
 two-card layer split of Flash-Next (18.6 vs 19.8 t/s, gate not met), block-ahead prefetch/page touch for CPU miss rows (neutral).

## M6. Smaller exact items worth one look
 - Graph-input staging ring (0047, +1.1-1.4 % Flash-Next, +14 % behind a slow link): scheduler waits once per split and copies <=4 MiB inputs into a USM host ring without a wait.
   Ours: GGML_SCHED_TIMELINE shows h2d 2.8 ms/pass only; expected <=1 %. LOW.
 - GDN rollback by replay (0086/0087/0091): -576 MiB (27B) / -216 MiB (Flash-Next) VRAM at 262K. For Flash-Next 216 MiB = 0.35 expert layer (~2 ms/pass, ~1 %). LOW; not bit-exact path claim ("a different program").
 - Fixed MTP width 3 (Flash-Next best in arcint: acceptance 73.5/66.6/60.3/54.8 % for width 2/3/4/5; 3 beat 4 by 5.5 %). We run --spec-draft-n-max 4 (rows=5 verify). Config-only screen: n-max 3.

## RANKED TOP-5 (arcint)
1. M1 doorbell CPU-miss tier (+10..+40 % decode Flash-Next; exact-class; effort L).
2. M3 prefill ring + loan/bigger ub (+20..+100 % prefill; exact; effort M).
3. M2 in-place host read + pair order (+3..+8 %; exact; effort M; needs pinned 28 GiB).
4. Fixed MTP n-max 3 screen (config only; -5..+5 %; exact vs plain).
5. M6 GDN replay for VRAM headroom (+~1 %; effort M).
