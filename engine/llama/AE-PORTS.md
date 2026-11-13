# AE ports onto the combo llama.cpp tree

Base: wt-combo at 59945a57a9812d6d987e386ad58f7cfc058f4b62 (MIT, llama.cpp).

## PR #31037 - trimmed MTP draft output head
- Files: src/llama-model.cpp, src/llama-model.h, src/models/qwen35.cpp, src/models/qwen35moe.cpp (moe extension is ours, not in the PR).
- Switch: env `LLAMA_MTP_DRAFT_VOCAB=<K>` (keep first K token-id rows of the MTP head; unset = off, the PR default).
  Optional `LLAMA_MTP_DRAFT_TYPE=<ggml type, e.g. q4_K>` requantizes the kept rows.
- GPU verify: model-load log line `MTP draft head trimmed to K of N tokens` (and `MTP draft head requantized from A to B`). Absent when switch is unset.

## PR #31415 - MTP graph reallocation fix
- Files: src/models/qwen35.cpp (graph_mtp token/embd input via ggml_build_forward_select + ggml_build_forward_order). Not applied to qwen35moe.cpp (code differs, no hadamard path).
- Switch: none (unconditional fix).
- GPU verify: no per-step graph reallocation/"graph splits" churn in MTP draft decode; no log line of its own.

Status: compile-checked only (llama-server, SYCL bmg_g21); never run on GPU.

## Q4_0 MoE reorder decode GEMV (AE, extension of existing kernel family)
- Root cause: ggml_sycl_mul_mat_id_mmvq_fused calls opt_for_reorder_id, which (and reorder_qw MoE switch, and
  ggml_sycl_mul_mat_vec_q_id_reorder_supports_type) only knew Q8_0/Q3_K/Q4_K/Q5_K/Q6_K/MXFP4. Q4_0 experts therefore stayed in AoS
  block_q4_0 (18 B blocks, misaligned 2-byte loads) and ran launch_mul_mat_vec_q_moe (~52 GB/s).
- Source: no new kernel; reuses mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_0>> (the dense Q4_0 reorder dot, same
  per-slice [qs][d] SoA layout), plus new reorder_qw_q4_0_moe (copy of the Q8_0 MoE per-expert repack). Same MIT licence as the tree.
- Files: ggml/src/ggml-sycl/ggml-sycl.cpp, ggml/src/ggml-sycl/mmvq.cpp.
- Switch: env `GGML_SYCL_MOE_Q4_0_REORDER=1` (default 0 = unchanged behaviour). Also needs GGML_SYCL_ENABLE_OPT=1 (default).
- GPU verify: `reorder_qw_q4_0_moe`-based repack on first decode (no log line); VTune/profile kernel changes from
  launch_mul_mat_vec_q_moe<...block_q4_0...> to mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<(ggml_type)2>>.
  Micro-bench: `test-backend-ops perf -o MUL_MAT_ID -b SYCL0` with/without the env (note: test uses its own tensors; reorder is lazy at first op).
- Risk: after reorder, prefill (ne11>8) on those experts goes through the per-expert fallback loop with dense reordered-Q4_0 handling
  (Q4_0 is not in the grouped-GEMM visitor, as before); verify prefill output and speed too. Correctness (NMSE) via test-backend-ops MUL_MAT_ID.

## IQ3_S / IQ3_XXS MoE reorder decode GEMV (AE, extension)
- Q4_K MoE already took the reordered MoE path (opt_for_reorder_id + reorder_supports_type), no change.
- IQ3_S, IQ3_XXS: dense reorder layout + reorder_vec_dot_q_sycl exist; MoE dispatch extended with per-slice reorder (reorder_qw_iq3_s_moe / _iq3_xxs_moe).
- Switch: env `GGML_SYCL_MOE_IQ_REORDER=1` (default 0). Files: ggml-sycl.cpp, mmvq.cpp.
- GPU verify: profile kernel `mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<IQ3_S>>` replaces `launch_mul_mat_vec_q_moe<256,8,block_iq3_s,...>`.
  Prefill falls back to the per-expert loop (no SoA stage for IQ3 in the grouped GEMM); check prefill speed.
- NOT done: IQ4_XS / IQ4_NL / IQ2_* have no reordered layout or reorder vec_dot anywhere in the tree (new kernels needed).

## Trimmed MTP head under tensor split (AE wiring, b50-dense)
- 017a: `LLAMA_MTP_DRAFT_VOCAB` + `-sm tensor` aborted at load (`GGML_ASSERT(size % chunk_size_full == 0)`,
  ggml-backend-meta.cpp): the output head is split by rows (AXIS_1) and the meta buffer only reads it whole, but the
  trim fill read a row prefix.
- Fix (src/llama-model.cpp, fill only): under LLAMA_SPLIT_MODE_TENSOR read the whole head once to host and take the
  prefix from it. The trim and its mask are not in the split table, so they are MIRRORED (a full copy per device; the
  draft head needs no cross-device gather).
- GPU verify: load log `MTP draft head trimmed to K of N tokens` with `-sm tensor`; draft acceptance unchanged vs untrimmed
  within the trim's vocabulary loss.

## Device-side allreduce interlock switch (AE wiring, b50-dense)
- ggml_sycl_comm_exchange_fast (shared SYCL context only) host-waits on both D2H copies per allreduce (~2 per layer), so the
  host cannot run ahead of the GPUs. The upstream code kept the device-side form (ext_oneapi_submit_barrier on the peer's
  D2H event) under `#else` because of the L0 event leak (level-zero#556).
- Switch: env `GGML_SYCL_COMM_DEVICE_WAIT=1` selects the device-side form; default 0 = unchanged. Needs the shared context
  (SYCL_ENABLE_DEFAULT_CONTEXTS=1, the fast exchange); DRIVER-RESEARCH: the fast path aborts on the v2 UR adapter, so test
  with SYCL_UR_USE_LEVEL_ZERO_V2=0. Watch host RSS / L0 event growth on long runs.
- GPU verify: log line `GGML_SYCL_COMM_DEVICE_WAIT: 1`; same G2/smoke.
