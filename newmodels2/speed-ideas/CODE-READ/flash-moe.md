# CODE-READ: flash-moe (danveloper/flash-moe; Metal/C, Qwen3.5-397B-A17B from SSD at 4.4 tok/s on M3 Max)
Read at /srv/noevia-models/b50-scratch/code-read/flash-moe: metal_infer/infer.m (expert IO l.205-300, 3031-3110, 3283, 3495, 3606-3640, 3832-3900), docs/{optimization-experiments-q4,io-and-gpu-exploration,plan-async-pread-pipeline}.md, metal_infer/train_predictor.py, CLAUDE.md. 58 logged experiments; this repo is mostly NEGATIVE evidence, which is useful.

## 1. Parallel pread + "trust the OS page cache"
1. `io_pool_init/io_pool_dispatch` (infer.m:3031-3100): K=4 experts of a layer read with parallel `pread()` on a thread pool, wall time = max of the 4 reads; no custom cache (Metal LRU, malloc LRU `malloc_cache_free` l.3495, LZ4 all slower). Deleting their Metal LRU gave +38%.
2. Ours: experts live in pinned host RAM (CPU computes in place) or GPU cache; no SSD tier for decode, so this mostly confirms the design.
3. Port: nothing. 4. n/a. 5. +38% when the custom cache was deleted (GPU memory pressure on unified memory; does not apply to discrete cards). 6. none.

## 2. Why every expert-prediction scheme lost: all-or-nothing per layer
`docs/optimization-experiments-q4.md` "Expert Routing Prediction (-18%)": previous-token (temporal) routing hits 25.6% of K=4; MLP on hidden state 31%; gate_proj "logit lens" 53% from pre-attention state. With parallel reads wall time = max, "P(all 4 hit) at 25% = 0.25^4 = 0.4%". Speculative early routing -38%; F_RDADVISE prefetch ~0 (unified memory contention -73% GPU).
Ours: identical structure - W2 shows the cost unit is the layer with >= 1 miss. At p_expert = 0.95, P(layer all-hit, K=10) = 0.60; our replay confirms layer-all-hit .57-.79 at 11-14K slots. Any predictor must be judged on "layers that become all-hit", not on recall.
Screen: use `layer-all-hit` (replay_lcnu_knn.py) as the metric for every cache/prefetch idea; abort if it does not rise by >= 5 points.

## 3. MTP is break-even for MoE-from-SSD
docs: verifying 2 tokens costs ~1.75x expert I/O for 1.7 tokens at 70% acceptance. Ours differs: experts are in RAM/VRAM and the CPU computes them in place, and the measured multi-row MMVQ (+10.7%, MMID_MMVQ_MAX_TOKENS=5) plus 2.9 accepted tokens/pass beat break-even. Keep MTP; the lesson is only that verify cost grows with the union of experts per layer (W2 bullet 3).

## 4. Deferred expert command buffer + fused combine
infer.m (deferred experts `finalize_deferred_experts` l.3841, `complete_deferred_experts` l.3884): CMD3 (expert forward + combine + residual + next norm) is submitted without waiting while the CPU encodes the next layer; routing top-K happens on CPU (`cpu_topk` l.783, 3 us). Needs host routing before the expert op, same as our `plan()`. Gain is the CPU-side overlap which our event-ordered relay already targets. No port.

## 5. FMA-rearranged dequant matvec (+12% on Metal)
`fma(nibble, scale*x, bias*x)` instead of `(nibble*scale+bias)*x`: changes float rounding, so not bit-exact; our SYCL Q4_K/IQ GEMV at 249/285 GB/s is already near bandwidth. No port.
