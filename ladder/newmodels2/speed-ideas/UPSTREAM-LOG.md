# Upstream Digest Triage Log (`speed-ideas-5`, Gemini 4 Neon)

Updated: 2026-11-21T09:21Z

- 2026-11-21 [llama.cpp #31428 `418fe97b`] `sycl: Improve Grouped XMX GEMM by avoiding SLM staging` -> **ALREADY_IN_TREE** (`engine/llama/ggml/src/ggml-sycl/fused-gemm-esimd.cpp` + `-ze-opt-enable-auto-large-GRF-mode` already present in `wt/speed-ideas-5`).
- 2026-11-21 [llama.cpp b12599..b12602] Releases -> **TRACKED** (SYCL change was #31428 above; check #32636 MoE cache graph-node reserve separately).
- 2026-11-21 [inferzero #72/#74 `e197680a`/`19d9501a`] `ARC_BATCH=64` (Alchemist Linux i915) & `ARC_XSPLIT_TAB=1` (B390 split race) -> **TESTED_EQUIV / N/A** (`UR_L0_BATCH_SIZE=16`, immediate cmdlists, v1/v2 L0, copy engine already queued in `1200-speed5-08b-27b-bal-ur-screen`; B50 Xe2 uses `xe` KMD, not i915).
- 2026-11-21 [inferzero L-audit `36fe637e`] A770 big-tile GEMM 64-bit addr recompute / B390 2D block loads -> **NOTED** (our Xe2 ESIMD GEMM already uses 2D block loads; check `gdn_recur` L1 prefetch if GDN shows up as bottleneck on 27B).
- 2026-11-21 [inferzero `34209c9b`, `a3a026be`, `60907693`, `f44337d5`, `356fa75a`, `07397072`, `1cae017d`, releases `2026.11.21.06/07`] Bench/PowerShell/doc/queue updates -> **SKIP** (no Xe2 kernel change).
- 2026-11-21 [ik_llama.cpp #2962 `2ecf12dd`] Raon-1 nano CUDA MTP fix -> **SKIP** (CUDA/Raon-1 specific).
- 2026-11-21 [OpenArc #200/#201/#203] Metrics/docs/tool-call -> **SKIP** (not SYCL/llama.cpp engine).
- 2026-11-21 [llama.cpp #32456 `44c20b1c`] `sycl: column-blocked gated_delta_net kernel` -> **PORTED (building `speed-r5-m`)** into `gated_delta_net.cpp` with B50-tuned `GGML_SYCL_GDN_COLS` (`>=512` warps auto `C=4`, covers both 27B 24-head/GPU and Flash-Next 48-head/GPU; A/B testable).
- 2026-11-21 [llama.cpp #31753 `a818a46f`] `sycl: add fused ADD, RMS_NORM, MUL and vectorize rms norm` -> **ALREADY_IN_TREE** (`add_rms_norm_mul_f32_sycl` already present in `norm.cpp`).
- 2026-11-21 [llama.cpp #32650 `e412c6f4`] `llama: remove fused lightning indexer gating` -> **SKIP** (we keep fused lightning indexer active for Flash-Next QSA).
- 2026-11-21 [inferzero `8ecffa86`/`b851d20a`] `ARC_GEMV_DEEP=D` (multi-window in-flight GEMV reads) & `ARC_GEMM_XW_PFL=1` -> **QUEUED_IDEA** (check Xe2 B50 MMVQ bandwidth utilization vs `GEMV_DEEP`).
- 2026-11-21 [Strata `6e38f588`/`bde1682d`] `hy4flash` AVX-VNNI + S8_K CPU kernels & 8-thread hybrid prefill -> **NOTED** (we already shipped AVX-VNNI across all 7 Flash-Next CPU multi-row dots in `speed-r5-j`/`r5-l`).
- 2026-11-22 [Project Maya `mw00/project-maya` v1.1.73] Audited `iq3v_avx2.inc`, `iq2v_avx2.inc`, `iq_avx2.cpp`, `q2_avx2.cpp`, `hy4_model.cu` (`HY4_HOT`), `glm_heat_evict.cpp`, `draft_policy.cpp`, `hy4_spill.hpp` -> **ADOPT_EXACT**: port all 7 AVX2/AVX-VNNI CPU MoE kernels (`speed-r5-p`), balanced per-GPU `-ts` + prompt-warm + live cache stats, and MTP `n_max`/ngram draft sweep; **SKIP** `hy4_spill` (both 27B & FN fit 100% 262K `q8_0` KV in VRAM) and **DROP** lossy `MISS_SKIP_W`/`ROUTE_AFFINITY`/`DEFER_CPU` (violate parity).

### 2026-11-24 (Neon triage of 2026-11-23 digest)
- 2026-11-23 [llama.cpp #32740 `23924232`] `ggml-sycl: compact bias on FLASH_ATTN_EXT` -> **SKIP** (ALiBi/kq_b bias only; neither 27B nor Flash-Next uses attention bias).
- 2026-11-23 [llama.cpp #15550 `30ec35ae`, b12650/b12651] `quantize: auto bpw` -> **SKIP** (offline quantizer, not engine runtime).
- 2026-11-23 [inferzero `90871ce8`..`2026.11.24.01`] Inkling-2 DSpark / fused OpenCL ops / `ARC_HEAD_Q` -> **NOTED/SKIP** (Inkling-2 specific; `ARC_HEAD_Q` is lossy head requant vs our lossless `LLAMA_MTP_DRAFT_VOCAB`; fused norm+quant/residual tracked in SYCL fusion backlog).
- 2026-11-23 [basalt #596/#604 `66e05112`] `qwen35: --kv nvfp4` -> **SKIP** (violates Owner Rule #1: never quantise KV cache, no 4-bit KV).
- 2026-11-23 [basalt #489 `edd52bdc`] `prefill: skip unused pinned expert copies` -> **NOTED** (verify Flash-Next prefill expert copy path; our hot-expert cache already stays resident).
- 2026-11-23 [ik_llama.cpp #2975/#2976/#2980] CPU FA GQA=3 / tok_embd dup / clamp -> **NOTED** (27B uses GQA=6, covered by our new `GGML_CPU_FA_F16_GROUPED_DECODE` in `speed-r5-s`).
