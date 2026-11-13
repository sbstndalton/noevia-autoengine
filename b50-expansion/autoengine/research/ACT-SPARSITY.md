# li59: activation sparsity (TEAL / CATS / PowerInfer) for the B50 SYCL engine

Read-only research, 2026-11-13. Nothing was built or run. Tags: **[up]** = measured upstream on other hardware; **[hdr]** = read from our GGUF headers (`ae/gguf.py`); **[est]** = my arithmetic or guess.

Sources: TEAL `FasterDecoding/TEAL` @fb7373c (**MIT** per gh SPDX, not Apache); CATS `ScalingIntelligence/CATS` (MIT); PowerInfer `Tiiny-AI/PowerInfer` @8bd56d6 (MIT); R-Sparse arXiv 2504.19449 and La RoSA arXiv 2507.01299 (abstracts only; licences not checked).

## 1. Qwen3.8-27B (qwen35, 64 layers + 1 MTP layer)

**Bytes per forward pass [hdr].** FFN gate/up/down = 10.71 GB. DeltaNet qkv/z-gate/out plus full-attention q/k/v/o = 4.89 GB. Output head = 1.04 GB. Total 16.64 GB, or 8.32 GB per card under tensor split, which is 37 ms at 224 GB/s.

**What gets sparsified.**
- **TEAL**: input sparsity on all 7 projections, by magnitude threshold, calibrated per tensor. That covers 15.6 GB, i.e. 94 % of the bytes.
  - Ideal skip at 40 %: 16.64 → 10.40 GB, **1.60x**. At 50 %: 8.84 GB, **1.88x** [est].
- **CATS**: thresholds SiLU(gate·x). The gate matrix is still read densely; it skips up rows and down columns, i.e. sparsity on the FFN only.
  - Ideal at 40 %: **1.21x**. At 50 %: **1.28x** [est].
  - At 40 % model-wide CATS is degenerate (TEAL paper: Llama-3-8B PPL 7.6e4).

**Upstream results [up], batch 1, fp16, gpt-fast:**

| setting | 40 % | 50 % |
|---|---|---|
| TEAL speed, A6000 Llama-3-8B | 1.42x | 1.63x |
| TEAL speed, A6000 Llama-2-7B | 1.53x | 1.78x |
| TEAL speed, A100 Llama-3-8B (0 % = 0.91x) | 1.25x | 1.33x |
| TEAL quality, Llama-3-8B (dense: PPL 5.87, 6-task avg 68.07) | PPL 6.21, avg 66.21 (−1.9) | PPL 6.67, avg 63.42 (−4.7) |
| TEAL quality, Llama-3-70B (dense: PPL 2.93) | PPL 3.52, −1.1 pts | PPL 4.30, −2.2 pts |

Also [up]: at 25 % on Llama-3-8B, TEAL PPL 5.94 vs CATS 6.78. CATS's own paper reports ~15 % wall-clock at 50 % MLP sparsity. R-Sparse (sparse channels + SVD low-rank remainder) is near-dense at 50 % and up to 43 % faster. La RoSA (PCA rotation folded into weights, then top-K, so sparsity is fixed and the kernel simpler): +0.17 PPL and 1.30x at 40 % on Llama-2-7B. Llama-3 loses much more than Llama-2; expect Qwen3.8, trained on more tokens, to lose at least as much as Llama-3 [est]. No paper tested Gated DeltaNet projections.

**Q4_K and layout (the crux).** The ggml weight layout is row-major. ne0 is the input dimension, and each Q4_K block is 256 consecutive input elements (144 B) [hdr: e.g. `ffn_down` (17408, 5120)]. So a zero input channel j is one nibble inside every output row.

Fraction of blocks that are all zero under unstructured, independent sparsity s [est]:

| granularity | s = 0.4 | s = 0.5 |
|---|---|---|
| 256 elements (Q4_K superblock) | 1e-102 | 9e-78 |
| 64 elements (Q4_K packs 2 sub-blocks per 32 B) | 3e-26 | 5e-20 |
| 32 elements (IQ4_NL/IQ4_XS) | 2e-13 | 2e-10 |

**With the current layout, input sparsity skips no bytes at all.**

Channel reordering does not rescue this: even channels zero 90 % of the time give an all-zero 32-block 3.4 % and a 256-block 2e-12 of the time (95 %: 19 % and 2e-6) [est]. SwiGLU sparsity is contextual, not PowerInfer's ReLU power-law hot/cold. Block-structured thresholding (zero whole 32-channel groups by norm) is a different, untested method, likely with more quality loss [est].

The working layout is **transposed storage**: each input channel is one contiguous row of n_out values, quantized along the output dimension.
- Every n_out (5120/6144/10240/12288/17408) divides by 256 [hdr]; a 5120-row is 2880 B in Q4_K. Bytes skipped = s × matrix bytes.
- The kernel becomes split-K axpy with partial-sum reduction. TEAL does column-major + SplitK + atomic adds. PowerInfer's `dequantize_mul_mat_axpy_sparse*` (ggml-cuda.cu:4479-4757) is the same idea but only Q4_0/F16, old DMMV style, with no K-quants.
- Transposing is not lossless: dequant→requant quantizes twice; requant from BF16 needs a download (owner approval). The per-tensor UD mix (Q3_K–Q8_0, IQ4_XS/NL [hdr]) must be redone.

**Interactions that cut the gain [est].**
1. **MTP n=2** verifies ~3 tokens per pass; only channels zero for all 3 can be skipped (independent: 50 % → 12.5 %). TEAL measured W_down 60 % at batch 1 → 38 % at batch 4 [up]; expect ~25–35 % union at batch 3.
2. **Allreduce is 87 % of a step today**, so 1.6x on weight reads ≈ 5 % end-to-end until the comm fix lands.
3. **Kernel efficiency:** upstream got 70–85 % of ideal on A6000, less on A100; plan ~60 % for a first Xe2 SYCL kernel with float atomics.

**Verdict [est].** After the comm fix, batch 1 without MTP at 40 % TEAL: 1.60x ideal → ~**1.3x per pass**. MTP already yields ~1.8–2 tokens per pass, so sparsity alone loses to MTP alone. With MTP kept (union ~25–30 %): ~1.3x ideal, **~1.15x** realistic, for ~1–2 eval points (Llama-3-like). Today, before the comm fix: ~5 %.

Port cost: kernels **L** (SYCL split-K sparse axpy per quant type, or one requantized type); layout **M–L** (transposed requant from BF16 with imatrix); calibration **M** (per-tensor histograms, TEAL greedy allocation); graph wiring **M** (threshold op, batch-union rule for verify).

Rank: below the comm fix and the speculative work. Worth one cheap measurement, not a port.

**Cheapest validation (a GPU run is needed; you can't simulate on CPU without activations).** One run of the existing 27B tensor-split container with `llama-eval-callback`-style tensor dumps, or a small `GGML_OP` hook, that writes `|x|` histograms of every matmul input. Use about 512 tokens of QA-named prompts, no MTP, about 2 min. Then, offline on the CPU:
- (a) TEAL thresholds for 40/50 %;
- (b) union sparsity over windows of 3 consecutive tokens (the MTP-verify proxy);
- (c) the all-zero 32/256-block fraction, natural and reordered, to confirm the zero above.

Step 2, only if (b) is ≥ 35 %: a dense-path masking op (zero below the threshold, no speed-up) and a perplexity/eval pass, to get Qwen3.8's quality loss before writing any kernel.

## 2. Flash-Next (qwen4exp, 48 layers, 512 experts, top-10, expert FFN 640)

**[hdr]** Per expert per layer: gate 0.556 + up 0.556 + down 0.634 = 1.75 MB (IQ2_* gate/up, IQ4_NL/Q2_0 down). Active experts read 10 × 48 × 1.75 MB = 0.84 GB per token. At 60 GB/s of host RAM that is 14 ms, so the measured 17.4 t/s (57 ms) is not bound by RAM bandwidth; it is CPU dequant/compute or scheduling [est].

PowerInfer's per-layer predictor is a trained MLP that guesses which ReLU neurons fire. In an MoE the router already does this, exactly and for free, at expert granularity. Hot-expert placement, given the measured skew (top 20 % of experts take 60 % of routes), is the coarse version of hot/cold neurons.

Neuron sparsity inside SiLU experts = CATS on 640-wide experts: gate dense; skip up rows (row-major, free) and down columns (down is (640, 2560), needs transposing). At 50 %: −34 % expert bytes/FLOPs, −16 % with up rows only [est]; helps only if the CPU is compute-bound. Quality on fine-grained SiLU MoE is unpublished. PowerInfer's own MoE path (`smallthinker/powerinfer/fused_sparse_moe`) assumes SmallThinker, trained with ReGLU for sparsity; it does not port to Qwen [est].

**Verdict:** nothing here beats router-hint prefetch plus hot-expert placement. The only candidate is a cheap experiment: CATS up-row skip in the CPU expert kernel, gated on a quality check.

## 3. Tiiny Pocket Lab: GPT-OSS-120B "int4 ~20 t/s"

- **Claim:** PowerInfer README, 2026-01-05 [up, vendor]. Attributed to TurboSparse plus PowerInfer hot/cold CPU↔NPU splitting.
- **Hardware** (bay41 review; bandwidths vendor-confirmed): CIX P1 SoC (12× Armv9.2, 32 GB LPDDR5X, ~102 GB/s) plus a discrete NPU (48 GB, ~154 GB/s), linked by PCIe 4 x4.
- **Model file:** `gpt_oss_120b_layer_27_36.q4_0_4x64.gguf`. That points to a **static layer split** across the two pools (layers 27–36 on one side) and Q4_0 4x64 repacking.
- **Per-token traffic:** 2.55 GB (5.1 B active × 0.5 B). The activation crossing PCIe is about 5.6 KB per step.
- **Measured by others [up, third-party]:** 16.85 t/s at 256 ctx (~28 % of the 60 t/s ceiling); 12.0 at 8K; 6.0 at 32K; 4.47 at 64K.
- **No public recipe** shows neuron sparsity applied to GPT-OSS. GPT-OSS uses SwiGLU, and no TurboSparse GPT-OSS was released.
- **Reading [est]:** the 20 t/s is MoE sparsity plus a two-pool layer split with parallel bandwidth. That is the same lever as our tensor and layer split, not an activation-sparsity trick.
