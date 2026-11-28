# llamafile (Mozilla-Ocho/llamafile, tinyBLAS + iqk CPU kernels) — code read 2026-11-23
Clone: .../code-read/llamafile (llamafile/llamafile/*). Correction to IDEAS-MATRIX #18 ("tinyBLAS is F32-only"): the tree has quantised mixmul and iqk kernels; but they are not a gain for us (below).

## M1. MixMul: per-expert row grouping (`llamafile/tinyblas_cpu_mixmul.inc`, class `MixMul`)
1. `mixmat()`: `build_row_pointers()` makes, for each expert, the list of (token, slot) rows routed to it (rowptr_thought_/rowptr_result_/rowptr_count_), `quantize_thought()` quantises the activations once (Q8_0 for Q4_0/Q8_0 weights; F32/F16/BF16 direct), then for each expert one `tinyBLAS` tile matmul over `rowptr_count_[expert]` columns - each expert's weights are streamed once for all tokens that use it. Types supported: F32, BF16, F16, Q4_0, Q8_0, Q1_0 only; the loop over experts is marked TODO(jart) parallelise (serial over experts, parallel inside).
2. Ours: ggml's `mul_mat_id` already groups per expert (row mapping), plus Maya/tiled multi-row kernels for IQ3_XXS etc. (`arch/x86/maya_moe_cpu_avx2.h`, byte-exact tests). No gain.

## M2. iqk kernels (`iqk_mul_mat.inc` 3132 lines; `iqk_mul_mat_moe`, `DequantizerIQ3XXS`, `mul_mat_qX_K_q8_K_IQ<nrc_y,...>`)
Templates over Ny=1..8 activation columns so a dequantised weight block is reused across columns (our `_mr_n`); IQ3_XXS dequant = `iq3xxs_grid` lookup + `keven_signs`; dot via `_mm256_maddubs_epi16`+`madd_epi16` (or `dpbusd` ONLY under AVX512-VNNI+VL; our CPU has AVX-VNNI 256 not AVX512). Float accumulation order differs from ggml's `vec_dot_*` => NOT token/bit exact vs our reference; our tiled kernel already uses `_mm256_dpwssd_avx_epi32` under `__AVXVNNI__` (koboldcpp.md). Reject.

## M3. sgemm.cpp dispatch (238 lines) / tinyblas_cpu.h (1338)
FP-only register-tiled microkernels (RM x RN tiles, 4-way unrolled `tinyBLAS`), `tinyBLAS_Q0_AVX2` for q4_0/q8_0: dot via `_mm256_dpbusd_epi32` when `__AVXVNNI__` (l.1042, 1186) else maddubs. Our `llamafile/sgemm.cpp` in the llama tree is the 4376-line upstream version of this. Nothing missing.

## Verdict: CPU matmul side of llamafile adds nothing exact that we lack. Skip. Remaining llamafile content (cosmopolitan packaging, chatbot, whisper/sd) is out of scope.
