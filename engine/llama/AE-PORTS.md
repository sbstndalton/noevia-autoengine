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

## InferSSD SSD expert sink + SYCL VRAM expert tier (port, Apache-2.0)
- Source: `engine/inferssd/engine` = wici-ai/inferssd @ 03b8d20a (Apache-2.0) plus our SYCL tier (stages A/C, IQ
  formats, host budget; `engine/inferssd/SYCL-TIER.md`). Licence and notices: `licenses/LICENSE-inferssd`,
  `licenses/NOTICE-inferssd`; copied files keep their SPDX headers (Apache-2.0, or MIT where adapted from llama.cpp).
- Full file list, every hook, differences and gaps: `SSD-PORT.md`.
- Build switch: `-DLLAMA_SSD_STORE=ON` (default OFF here; turns on `GGML_SYCL_SSD_TIER`). Runtime switch: any `--ssd-*`
  option (`--ssd-expert-source`, `--ssd-vram-budget`, `--ssd-vram-budget-pinned`, `--ssd-host-budget-mib`,
  `--ssd-host-headroom-mib`, `--ssd-settings`, `--ssd-telemetry`, ...) and `--defer-experts`. Without them nothing
  changes at run time (no SSD runtime, sink or tier is created).
- Scope: single-token decode through the CPU sink + SYCL tier, CPU-sink grouped prefill. Multi-token decode batches
  (MTP draft verify) run MUL_MAT_ID over the mapped experts; the MTP draft context has no SSD runtime.
- GPU verify: see SSD-PORT.md "GPU validation". Status: compile-checked only; never run on a GPU.

## Static hot-expert GPU pin (AE, branch hotx)
- Files: src/llama-hot-experts{,-plan}.{h,cpp}, src/llama-graph.cpp (build_moe_ffn two passes), src/llama-context.cpp,
  src/llama-model.{h,cpp}, tests/test-hot-experts.cpp; policy crate rust/hot-experts. Details: `HOTX.md`.
- Switch: env `AE_HOT_EXPERTS=<ranked hot.tsv>` (unset = off, unchanged behaviour). Budget/placement envs in HOTX.md.
- GPU verify: `llama_hot_experts: pinned P experts of L layers (...)` WARN line at context creation.

## IQ4_NL / IQ4_XS weight reorder (port of llama.cpp PR #31998, MIT, open upstream)
- Source: ggml-org/llama.cpp PR #31998 "sycl: add IQ4_NL and IQ4_XS weight reorder" @ 2ceca9d4 (Titaniumtown), same
  licence as this tree. Files: convert.cpp, dequantize.hpp, fused-gemm.cpp (fg_soa for IQ4), getrows.cpp, ggml-sycl.cpp
  (reorder_qw_iq4), mmvq.cpp, quants.hpp, vecdotq.hpp, tests/test-backend-ops.cpp.
- Hand-merged: mmvq IQ4_NL keeps our GGML_SYCL_IQ4NL_NCOLS multi-column path for unreordered weights; the reordered
  branch comes first. fused-gemm.cpp include order.
- Switch: env `GGML_SYCL_IQ4_REORDER=1` (default 0: `ggml_sycl_supports_reorder_mmvq` returns false for IQ4, so nothing
  is reordered and behaviour is unchanged). 2D weights only; IQ4 MoE experts are never reordered (not in
  opt_for_reorder_id), the SSD decode engine uses its own buffers.
- Interaction: the plain-layout fused GLU (iq4_xs gate + q5_K up, UD-Q4_K_XL 27B) declines reordered weights and falls
  back to two reordered GEMVs. Measure the 27B with the switch on before claiming the ~3-4 ms/pass.
- Upstream (B70, m=4096 k=14336): iq4_nl n=1 316 -> 70 us, n=8 2633 -> 132 us; iq4_xs 1.2-1.5x.
- ESIMD grouped GEMM: reordered IQ4_XS is kept off it (its reordered IQ4_XS layout differs from reorder_qw_iq4; only
  reachable if IQ4 MoE reorder is ever added). Reviewer (Opus, 08:17Z): no correctness defect found otherwise.
- GPU verify (after 13:05Z): syntax check, image, test-backend-ops MUL_MAT + GET_ROWS iq4_nl/iq4_xs with
  GGML_SYCL_IQ4_REORDER=1 (and =0 as control), then 27B ABAB 0 vs 1 on the frozen config.
- Status: merged on CPU only; not yet compiled.

## Reordered fused gate + up for same-type IQ4_XS (council r1 item 4, branch iq4glu off iq4reorder)
- Wiring only, on the #31998 port: `reorder_vec_dot_iq4_32` gets `activations` / `load32` / `apply` (the split
  `dot32`: same dp4a sums and multiply order), IQ4_NL / IQ4_XS get `load_activations`; `ggml_sycl_mul_mat_vec_q_glu_reorder`
  takes IQ4_XS at 1..8 columns; `ggml_sycl_mul_mat_glu_fused` treats same-type IQ4_XS as `reorder_pair` when
  `GGML_SYCL_IQ4_REORDER=1`. Mixed iq4_xs / q5_K pairs stay on the plain kernel. Switch off = unchanged.
- Tests: test-backend-ops MUL_MAT_VEC_FUSION iq4_xs (8704 x 5120 and 33 x 512, 1..8 columns, SWIGLU/GEGLU), run at
  GGML_SYCL_IQ4_REORDER 0 (plain fused kernel) and 1 (reordered fused kernel).
- Ship gate (VERIFIED-PLAN item 4): fused iq4_xs < 300 us/call in the op profile; 27B ABAB >= +2.5 % @4K in both
  pairs over iq4reorder alone; G2 pass; smoke >= 9/10.
