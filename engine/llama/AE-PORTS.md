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
