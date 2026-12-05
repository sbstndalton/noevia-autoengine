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

## Indexed-bias flash attention on SYCL (merge fix for upstream v1.1.1 bias API)
- Source: review blocker on the v1.1.1 merge (ac7aa904c); not an Unsloth pin. Upstream v1.1.1 renamed the FA bias API
  (`ggml_flash_attn_ext_set_bias` / `ggml_flash_attn_ext_bias_is_indexed`, old `add_indexed_bias` /
  `has_indexed_bias` deprecated) and added dense (non-indexed) bias. The merged SYCL supports_op rejected ANY bias,
  which sent Inkling 2 indexed-bias attention to the CPU.
- Files: ggml/src/ggml-sycl/ggml-sycl.cpp (FLASH_ATTN_EXT supports_op now rejects only non-indexed bias),
  fattn-dpas.cpp (SPLIT_NB branch of the q4_0/q8_0 DPAS kernel now adds the indexed bias like every other branch; it
  only runs with GGML_SYCL_FA_DPAS_SHARED_KV=3/5), fattn-common.hpp, fattn-mkl.cpp, fattn-sparse.cpp (deprecated
  `has_indexed_bias` -> `bias_is_indexed`, same meaning). src/llama-graph.cpp already used `set_bias`.
- Path audit for indexed-bias nodes: TILE, VEC (bias passed via launch_fattn), DPAS q4_0/q8_0 (all variants incl.
  SPLIT_NB after this fix), DPAS F16 (base, wave32, deep128), MKL (only with GGML_SYCL_MKL_FA_INDEXED_BIAS=1) all add
  `bias[idx[k,q], h, q]` to the mask value. oneDNN SDPA and the sparse gather path reject indexed bias and fall
  through. Dense bias still goes to the CPU (no SYCL kernel reads it).
- Switch: none (restores the pre-merge behaviour of our fork, where indexed bias ran on SYCL). No default changed.
- GPU verify: test-backend-ops -o FLASH_ATTN_EXT -b SYCL0 (indexed-bias cases must run on SYCL, not be skipped);
  Inkling 2 with GGML_SCHED debug / no CPU FA split; compare logits vs the pre-merge image.
- Status: compile-checked only.

## SYCL weight scales on MUL_MAT / MUL_MAT_ID (merge fix: Inkling 2 NVFP4 experts ran on the CPU)
- Source: regression of the v1.1.1 merge (ac7aa904c), not an Unsloth pin. Upstream #28898 (a38695013) turned the
  `.scale` of NVFP4 / F8_E4M3 weights into a source of the matmul (src[2] of MUL_MAT, src[3] of MUL_MAT_ID) and made
  the SYCL supports_op refuse every op that has one. Inkling-2-Mini-UD-Q4_K_M has per-expert scales on its 40 NVFP4
  `ffn_gate_up_exps` / `ffn_down_exps`, so the loader's buffer test put them on the CPU ("cannot be used with
  preferred buffer type SYCL0, using CPU instead"): 44 of 48 MoE visits ran on the CPU, graph splits 43 -> 129,
  decode 25.3 -> 15.0 tok/s, 4K-prompt prefill 200 -> 63 tok/s. Before the merge our graph applied the same scales
  as REPEAT + GET_ROWS + MUL on the GPU.
- Behaviour: SYCL runs scaled MUL_MAT / MUL_MAT_ID: the product as before, then `dst *= scale` in one small kernel
  (per tensor, per output row, per expert or per row and expert, any strides; MUL_MAT_ID takes the expert from ids
  and leaves skipped slots, id < 0, untouched), like the CUDA epilogue. One multiply per element, as the old MUL, so
  the products are the same. Activation scales (src 1) and scales in a split (row-parallel) buffer still refuse.
  Fusions that consume a matmul decline a scaled one (ggml_sycl_can_fuse, fused MMID+GLU, Inkling 2 depth mix and
  loop controller), so no fused kernel drops a scale.
- Files: ggml/src/ggml-sycl/ggml-sycl.cpp (ggml_sycl_weight_scale_supported, ggml_sycl_mul_mat_weight_scale,
  compute_forward, supports_op, MMID+GLU fusion), common.hpp (ggml_sycl_has_weight_scale), fusion.cpp, inkling2.cpp.
- Switch: none (restores the pre-merge placement). F8_E4M3 matmuls, which upstream's refusal also sent to the CPU,
  now run on SYCL too (test-backend-ops below covers them).
- GPU verify (MS02, B50): test-backend-ops -b SYCL0 MUL_MAT_ID 1386/1386 and MUL_MAT 2691/2691 pass; 163 NVFP4 /
  F8_E4M3 cases with scales (per tensor, per expert, per row and expert, strided views, skipped ids) run on SYCL
  instead of "not supported" (us2: 194 not supported, 0 run). Inkling-2-Mini preset: splits 43 / 43 as production,
  no "using CPU instead" for the experts.

## Inkling 2 short-conv fusion with in-place recurrent states (merge fix: GGML_SYCL_INKLING2_FUSE bit 8 stopped)
- Source: regression of the v1.1.1 merge (ac7aa904c), not an Unsloth pin. Upstream now reads recurrent states in
  place from the cache (llm_graph_context::build_rs: "move the gathered states into their cells, the readers then
  read them from the cache"), so in `convolve()` the `past` view and the state cell of the CPY store are the same
  memory. try_fuse_short_conv refused any overlap of the state cell with past, so the fused short conv (CONCAT +
  state store + SSM_CONV + taps + ADD + SCALE in one kernel) never ran; upstream's conv-window fusion (#31355, which
  runs first in the graph loop) took the CONCAT instead and left the rest unfused (Inkling-2-Mini decode: ~12k extra
  CONCAT/CPY/SSM_CONV/ADD/SCALE launches per 64 tokens, profile 2479 -> 2829 ms).
- Behaviour: the fusion accepts a state cell that aliases past exactly (same pointer and strides, one slot): each
  work item reads its past before it stores, so a single run per row stores in the kernel as before; with several
  runs per row (Ts > 8, not in place) the kernel skips the store and a second small kernel writes the new state (the
  last K-1 inputs, all from cur) after it on the same in-order queue. Any partial overlap still declines. With
  GGML_SYCL_INKLING2_FUSE set, the Inkling 2 matchers see a CONCAT before the conv-window fusion; without it the
  graph loop is unchanged.
- Files: ggml/src/ggml-sycl/inkling2.cpp (try_fuse_short_conv, launch_short_conv_store_state,
  sycl_short_conv_args::store_state), ggml-sycl.cpp (graph loop order).
- Switch: GGML_SYCL_INKLING2_FUSE (default 0, unchanged); GGML_SYCL_FUSE_CONV_WINDOW unchanged.
- GPU verify (MS02, B50): test-backend-ops -o SHORT_CONV -b SYCL0 82/82 with GGML_SYCL_INKLING2_FUSE=63 and 0; the
  12 in_place=1 cases fuse with =8 (us2 lib: no fusion) incl. Ts=33 S=2 (separate state store). Inkling-2-Mini:
  CONCAT+fused7/8/40 counts as production.

## Unsloth #240 - qwen4exp: MTP heads that share the target's token_embd/output
- Source: unslothai/llama.cpp PR #240, pinned 7aec5148ad4b1a4e526490c75c5ae0331e4c5769 (base a38695013). Upstream v1.1.1
  has Qwen4Exp MTP (ggml-org#29761) but not this.
- Behaviour ported: (1) a qwen4exp file without `token_embd`/`output` (the `mtp-*-shared-*.gguf` heads) loads
  (`token_embd` uses the trunk flags, so it is optional only in an MTP-only file; a missing `token_embd` is no longer
  duplicated as `output`). When such a head is created as an MTP draft context (`LLAMA_CONTEXT_TYPE_MTP`, ctx_other =
  target ctx), `cparams.model_tgt` records the target and `graph_mtp` takes the embedding and LM head from it; the
  target's devices get a backend in the draft context. Any other use of such a head throws a clear error.
  `cparams.ctx_other` stays unset (for draft-mtp it means "shares the target's memory"). (2) `graph_mtp` builds the
  k-pool input only for a QSA MTP block (`compress_ratios[n_layer] > 0`); heads with ratio 0 (dense MTP block, all
  Unsloth self-contained heads) used to abort on the first decode with `GGML_ASSERT(buffer)`.
- Added beyond the pin: `get_weight_scale` / `get_input_scale` also look in `cparams.model_tgt->w_scales`, so a lent
  `output` that carries a `.scale` (FP8/NVFP4) is multiplied with its scale (the pin only looks via ctx_other).
- LLAMA_MTP_DRAFT_VOCAB (our trimmed head, PR #31037 section): unchanged for heads with their own `output` (the
  owner's `mtp-Qwen4-35B-A3B-Q8_0.gguf` has both `token_embd` and `output`, and compress_ratios[40] = 4, so neither
  new path is taken for it: bit-identical). For a shared head the trim cannot be cut at load (the target is only known
  at context creation): the loader logs "LLAMA_MTP_DRAFT_VOCAB ignored ... shared head" and the draft scores the
  target's full head (correct, no trim speed-up). Known limit: a Hadamard-folded target `output` is not rotated for a
  shared head (hdmd is per model); none of our models fold `output`.
- Files: src/llama-context.cpp, src/llama-cparams.h, src/models/qwen4exp.cpp, src/llama-graph.cpp, src/llama-model.cpp.
- Switch: none. Only previously failing cases change (shared heads failed to load, dense-MTP heads asserted); working
  models take the same graph. No fork switch touched.
- GPU verify: Qwen4-35B-A3B + `-md mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp`: greedy output and acceptance
  identical to the pre-port image, with and without LLAMA_MTP_DRAFT_VOCAB (log shows "MTP draft head trimmed").
  If a shared head is available: same output as the self-contained head; a dense-ratio head decodes without assert.
- Status: compile-checked only.

## Unsloth #241 - superseded GLM-5-Next / Qwen MTP / readahead carry-overs
- Source: unslothai/llama.cpp PR #241, pinned aab1d3829a31b76bae5ff74e0e5e1e1a840b10aa (final diff vs base b671865c7:
  ggml-cuda common.cuh + ggml-cuda.cu, src/llama-memory-hybrid-idx.cpp).
- Qwen MTP part = CUDA graph cache keyed by shape: CUDA-only, skipped.
- Readahead part (`llama_prefetch` on macOS): already in our tree (the guard covers `__APPLE__`); nothing to port.
- GLM-5-Next NextN draft graph: already in the pin's base (not in the final diff); GLM indexer cache kept F16 under a
  quantized -ctk: GLM-5-Next only and changes GLM output under -ctk q8_0, skipped per group scope (not Qwen).
- Files: none. Switch: none. Status: nothing ported.

## Unsloth #464 - default a missing NVFP4 / FP8 weight scale to 1.0
- Source: unslothai/llama.cpp PR #464, pinned f08da2662f278e4159a6720f4643265f899f04d5 (base 918fe468d). Upstream
  v1.1.1 carries ggml-org#28898, which made `.scale` mandatory for NVFP4/F8_E4M3 matmul weights.
- Behaviour: a file with no `.scale` tensor at all for such a weight loads (one warning with the count and first
  name) and each weight gets a scalar F32 scale of 1.0 in `w_scales`, on the weight's buffer type (CPU device buffer
  for CPU extra types); tied tensors of one name share one scale; memory-fit pass gets dummy buffers. A scale present
  in the file but unused by the arch still throws; virtual models (`files.empty()`) keep upstream's error.
- Files: src/llama-model-loader.cpp/.h, src/llama-model.cpp/.h (`load_tensors_default_scales`). Applied cleanly.
- Switch: none: only files that upstream v1.1.1 refuses to load change; files with scales take the same path.
  Interaction: an NVFP4/FP8 `output` without a scale now has a w_scales entry, so LLAMA_MTP_DRAFT_VOCAB leaves it
  untrimmed (same rule as a file scale).
- GPU verify: load an NVFP4 or FP8 GGUF without `.scale` tensors on SYCL (warning printed, model runs; compare with a
  copy that has `.scale` = 1.0: identical logits). Normal Q4/Q8 models: no warning, same output.
- Status: compile-checked only.

## Unsloth #447 - faster dist sampler softmax (UNSLOTH_FAST_DIST, default OFF)
- Source: unslothai/llama.cpp PR #447, pinned 0bc8e1c228d2416f7a12c16cbdd36d71ec0a34d3 (5 commits on d141011c2).
- Behaviour: max logit from 8 independent running maxima (NaN / +-0 fall back to the scalar loop); temp 1.0 skips the
  divide; dist computes exp, the running sum and a prefix every 64 candidates in one pass, selects by binary search over
  the prefixes and rescans one block; on x86-64 glibc builds with AVX2+FMA, expf runs 4 lanes at a time as a copy of
  the glibc FMA expf, used only if a runtime probe (sampled inputs, FP env held) matches the process expf.
- Files: src/llama-sampler.cpp, tests/test-sampling.cpp (applied cleanly).
- Switch: UNSLOTH_FAST_DIST=1 turns the whole fast path on; default OFF on this fork (the upstream pin is default on).
  Gated because bit-identity is not provable by reading: the vector expf is checked by a sampled probe only, and our
  icpx build may link the libimf expf and use a fast FP model. LLAMA_SAMPLER_DISABLE_FAST_DIST still forces it off.
  test-sampling runs its fast child with UNSLOTH_FAST_DIST=1.
  Checked on MS02 (CPU only, no GPU): test-sampling passes; `test-sampling --dist-dump` gives identical bits with and
  without UNSLOTH_FAST_DIST=1. Under icpx the untouched reference dist path raises FE_INVALID on -inf logits (SIGFPE
  only when traps are enabled, as the pin test does), so the test skips trap enabling on __INTEL_LLVM_COMPILER.
- GPU verify: seeded sampling (temp 0.8, fixed seed) through llama-server with and without UNSLOTH_FAST_DIST=1:
  identical tokens and n_probs; run test-sampling in the image (fast == ref is asserted). Then sampler ms per token.
- Status: compile-checked only.

## Unsloth #469 - greedy chains take the argmax of the logits row (UNSLOTH_GREEDY_ARGMAX, default OFF)
- Source: unslothai/llama.cpp PR #469, pinned 248dccb8faca60babff4a99abf09c4c5a10c13ac (2 commits on 800ae7e23).
- Behaviour: when the chain is greedy (temp 0 or top-k 1 last; no grammar, reasoning budget, mirostat or n_probs;
  only order-keeping stages; optional penalties) common_sampler_sample takes the argmax of the biased and penalized
  logits row instead of building and running the candidate array; skipped when a backend sampler already sampled.
  reset_samplers also clears the history (the penalties window) when the switch is on.
- Files: common/sampling.cpp/.h, common/common.cpp, tests/test-sampling-greedy-argmax.cpp, tests/CMakeLists.txt
  (applied cleanly).
- Switch: UNSLOTH_GREEDY_ARGMAX=1; default OFF on this fork (the upstream pin is default on). Gated because an exact
  tie goes to the lowest token id where a sorting stage (top-k) may pick another, so it is not bit-identical in every
  case. Upstream kill switches LLAMA_SAMPLE_GREEDY_FAST=0 / LLAMA_SAMPLE_GREEDY_PENALTY=0 still apply. ctest sets
  UNSLOTH_GREEDY_ARGMAX=1 for the greedy-argmax tests. New helper common_sampler_greedy_argmax_enabled().
- GPU verify: temp 0 completions (with and without repeat penalty, with a logit_bias) with UNSLOTH_GREEDY_ARGMAX=1
  vs unset: identical text; then sampling ms per token from the timings.
- Status: compile-checked only.

## Unsloth #95 - penalties indexed by token id
- Source: unslothai/llama.cpp PR #95, pinned 496a8a646f19b244b5e2eaf4cf64f920ed31c1a3 (3 commits on 84f712946).
- Behaviour: when cur_p is still the untouched identity array (size n_vocab and data[i].id == i), the penalties
  sampler walks its token_count map (at most penalty_last_n entries) and penalizes data[id] directly instead of
  probing the map once per candidate; ids outside the array are skipped. Otherwise the old scan runs.
- Bit-identical by reading: each penalized candidate gets the same float ops (shared lambda) and the same count; only
  the visiting order changes, and candidates are independent. No switch.
- Files: src/llama-sampler.cpp, tests/test-sampling.cpp (applied cleanly).
- GPU verify: completion with repeat_penalty 1.1 and frequency_penalty 0.5 before and after: identical text at temp 0
  and with a fixed seed.
- Status: compile-checked only.

## Unsloth #335 - flag the outputs of every backend sampling chain
- Source: unslothai/llama.cpp PR #335, pinned b240c56069c24a87272f76be2678d04400d39ef8 (src/llama-graph.cpp).
- Already in upstream v1.1.1 as ggml-org 40f4f4ac9 ("graph: mark every sampling chain as an output to prevent
  aliasing": t_sampling_all is flagged with ggml_set_output when outputs are set). Conflict resolved to ours.
- Files: none. Switch: none. Status: nothing ported (already present).

## Unsloth #429 - server --cache-ram auto
- Source: unslothai/llama.cpp PR #429, pinned 65a6d3f7d10e1a29fc1890d8ab32792b50657672 (6 commits on f5e6915c2).
- Behaviour: `--cache-ram auto` (or LLAMA_ARG_CACHE_RAM=auto) sizes the prompt cache after the model loads:
  min(8192, (available - max(2 GiB, total/8)) / 4) MiB, 0 below 256 MiB, 8192 if unknown. Linux reads MemAvailable
  minus mmap-ed host weights, capped by the cgroup (v1/v2, mountinfo-aware) headroom and limit; recomputed on a
  resume from sleep. Decision models keep the cache off.
- Files: common/arg.cpp (merged next to our --ctx-checkpoint-tail option), common/common.h,
  tools/server/server-common.cpp/.h, tools/server/server-context.cpp, tools/server/README.md, tools/cli/README.md,
  tests/test-arg-parser.cpp, tests/test-server-component.cpp.
- Switch: none needed: opt-in through the new `auto` value; numeric --cache-ram and the default 8192 are unchanged,
  and the cache size has no effect on model output.
- GPU verify: start llama-server with `--cache-ram auto` in the container: log line "--cache-ram auto: prompt cache
  size limit N MiB (host RAM ...)" with N matching the container memory limit; without it, the old 8192 line.
- Status: compile-checked only.

## Unsloth #268 - host-weight prefetch, faster MoE cache, seeding under llama-server (partial port)
- Source: unslothai/llama.cpp PR #268, pinned 1d1e4f54979f7c9f8c6e50eeb031bdf7f7d4dff1 (base 0df40737c, in v1.1.1).
  Its pin note asks for unslothai#274 ("reconcile ggml op-count asserts"); #274 is Unsloth CI tooling only
  (scripts/unsloth/reconcile_op_count.py + workflows) that rewrites GGML_OP_COUNT static asserts when a pin adds an
  op. We do not add the pin's GGML_OP_MOE_CACHE_LOOKUP op, so the op count is unchanged and #274 has nothing to port.
- Our MoE cache is upstream's (v1.1.1) plus AE additions (warm seed from a TSV with pins, neg slot, adapt swaps,
  host __builtin_prefetch, prompt-warm, per-device MiB override). It does not derive from #268. Option names and
  semantics used by models.ini (moe-cache-mib N, moe-cache-dev-mib, moe-cache-seed FILE, moe-cache-cpu-share,
  LLAMA_MOE_CACHE_SEED=<path>, LLAMA_MOE_CACHE_PREFETCH, ...) are unchanged.
- Ported (backend generic):
  - ggml/src/ggml-alloc.c: after a failed compute buffer allocation, n_nodes/n_leafs are reset so the next
    alloc_graph reserves again instead of using assignments into the freed buffer. Bug fix, no switch.
  - src/llama-context.cpp sched_copy_experts: the MoE ids are read on the backend the scheduler assigned them to
    (fallback: the copy backend). Same data, no switch.
  - src/llama-moe-cache.cpp copy_experts / src/llama-context.cpp: a cached run shorter than
    UNSLOTH_MOE_CACHE_MIN_COPY_MIB is uploaded from host with its neighbours instead of a device copy (copy_experts
    returns -n). Switch UNSLOTH_MOE_CACHE_MIN_COPY_MIB (default 0 = off; the pin hard-codes 4 MiB). Output identical
    (same expert bytes either way); gated because it is a CUDA-measured perf trade-off.
- Skipped, and why:
  - Scheduler host-weight prefetch (ggml-backend.cpp staging arena + copy queue, GGML_SCHED_PREFETCH*,
    ggml_backend_sched_set_prefetch_callback/headroom, llama-context sched_prefetch_mode): the pin itself refuses
    SYCL in ggml_backend_sched_prefetch_backend_ok ("weights in mmap'ed memory must be uploaded through the pinned
    staging of set_tensor, which the async copies skip"), even with GGML_SCHED_PREFETCH=2. On our SYCL-only hosts it
    would be dead code on top of our own heavily modified scheduler (KV split prefetch, async input H2D, timeline).
    Revisit only with a SYCL pinned-staging async path.
  - GGML_OP_MOE_CACHE_LOOKUP device lookup, ggml_backend_tensor_copy_regions_async (batched copies), cuda/
    moe-cache.cu, copy-regions.cu, materialize/release of mmap'ed experts, available-memory probes, RPC/virtgpu/meta
    guards: CUDA/HIP only (CPU returns unsupported; no SYCL kernel).
  - End-of-prompt cache seeding from the staged experts (build_seed_ids, moe_cache_seed_begin/end, LLAMA_MOE_CACHE_SEED=0,
    _SEED_PREV, _SEED_CHECK): needs the pin's rewrite of llama-moe-cache.cpp and clashes with our LLAMA_MOE_CACHE_SEED
    (a TSV path here). Our prompt-warm path covers the same idea (seed from prompt routing after prefill).
  - fit.cpp MoE cache lowest-priority sizing (LLAMA_FIT_MOE_CACHE, default on in the pin) and common.cpp load-mode
    decisions: change the default --fit placement with --moe-cache-mib N and are tied to the device lookup; not ported.
- GPU verify: a run with --moe-cache-mib N and UNSLOTH_MOE_CACHE_MIN_COPY_MIB=4 vs unset: identical text at temp 0;
  compare prefill t/s of an 8k prompt (large ubatches hit copy_experts). The ids/alloc fixes need no switch: normal
  MoE cache runs (models.ini presets) must behave as before.
- Status: compile-checked only.

## Unsloth #251 - --moe-cache-mib auto (size the MoE cache from the fit)
- Source: unslothai/llama.cpp PR #251, pinned 79629e9c48bf86f11d73d925876bafb25dc72ff1 (base 951d465f5, in v1.1.1).
- Behaviour: `--moe-cache-mib auto` (or -1, or LLAMA_ARG_MOE_CACHE_MIB=auto) with --fit on, a MoE model and a single
  GPU: the fit moves all routed experts to host RAM and gives the MoE cache the device memory left (shrinking up to 4
  times by the measured overshoot), unless the plain layer split would keep >= 80% of the expert weights on the device,
  or the cache would be below 2x the one-token minimum (new llama_model_moe_cache_min_size in llama-ext.h). The size the
  fit chose is written back to params (server sleep/wake reload). llama-fit-params prints `--moe-cache-mib N`.
- Files: common/arg.cpp (parser now takes a string; integer values parse as before), common/common.cpp/.h,
  common/fit.cpp/.h (new moe_cache_auto argument), src/llama-ext.h, src/llama-moe-cache.cpp (min size; counts looped
  layers once only when UNSLOTH_MOE_CACHE_DEDUPE is on, matching the cache), tools/fit-params, tools/llama-bench.
- Switch: opt-in through the new `auto` value; numeric --moe-cache-mib (models.ini 10600 / 0) is unchanged. The pin's
  fit change "measure a shared (MTP) context at the placement being tried" alters the default --fit for every model
  with an MTP head, so it is gated: active with --moe-cache-mib auto or UNSLOTH_FIT_SHARED_PLACEMENT=1 (default OFF).
- GPU verify: single-B50 MoE preset with `fit = on`, `moe-cache-mib = auto`: log "moe cache auto: all routed experts in
  host RAM, cache N MiB" (or the 80% resident / below-minimum message); llama-fit-params with --moe-cache-mib auto prints
  the size. Multi-GPU presets must log "needs a MoE model on a single GPU" and run as without a cache.
- Status: compile-checked only.

## Unsloth #421 - one MoE cache entry per expert weight for looped layers (UNSLOTH_MOE_CACHE_DEDUPE, default OFF)
- Source: unslothai/llama.cpp PR #421, pinned e9d411376bed717cb8295c8a4f7a265719dddd54 (base a38695013, in v1.1.1).
- Behaviour: a cached layer whose expert tensors read the same weights as an earlier layer of its group (looped
  layers, e.g. inkling2_loop; a whole view of a weight counts as the weight) shares that layer's slots: one cache
  entry and one upload per expert, its experts counted once in host bytes / budget split / max slots; the owner's
  visit advances the LRU clock once per ubatch; trace header MCT2 records the owner (scripts/moe-cache-tune.py reads
  it, tests/test-moe-cache-tune.py checks the replay).
- Our additions follow it: prompt-warm counts of a shared layer go to its owner (non-owner layers have no LRU slot
  map); the TSV warm seed skips non-owner layers (seed_slot already refuses a layer without a slot map).
- Files: src/llama-moe-cache.cpp, scripts/moe-cache-tune.py, tests/test-moe-cache-tune.py (python, passes on MS02).
  tests/test-llama-archs.cpp INKLING2_LOOP host-experts case not added (it would need the switch set).
- Switch: UNSLOTH_MOE_CACHE_DEDUPE=1 (default OFF on this fork; the pin is default on). Gated because the cache
  state differs, and with moe-cache-cpu-share > 0 which misses go to the CPU depends on it (CPU vs GPU numerics).
  LLAMA_MOE_CACHE_DEDUPE=0 still forces it off. With the switch off every layer is its own owner (old behaviour, same
  log lines).
- GPU verify: an inkling2_loop (or any looped-layer MoE) preset with a MoE cache and UNSLOTH_MOE_CACHE_DEDUPE=1: log
  "N layers read the experts of M layers, one cache entry per expert", higher hit rate in the [moe-cache] stats;
  temp 0 text identical to the switch off with moe-cache-cpu-share 0. Non-looped models: no change in logs.
- Status: compile-checked only.

## Unsloth #266 - populate the non-lazy ranges when MAP_POPULATE is skipped (UNSLOTH_MMAP_POPULATE, default OFF)
- Source: unslothai/llama.cpp PR #266, pinned af3b2bc3201ecf75cf7fd1fbb1f76e264920809d (7 commits on master 490b34717).
- Behaviour: a model file with lazy-read tensors is mapped without MAP_POPULATE; the loader now faults in
  (madvise MADV_POPULATE_READ, Linux 5.14+) the page runs of the tensors read from the mapping (not lazy, not
  skipped), all or nothing per file, only if they fit a RAM budget = MemAvailable - max(2 GiB, MemTotal/16), clamped
  by the cgroup v1/v2 limits of the process and its ancestors (mountinfo-aware), minus the files that keep
  MAP_POPULATE. Skipped with AE_LOAD_HYGIENE (prefetch_size 0), NUMA, no_alloc.
- Files: src/llama-mmap.cpp/.h (populate, page_runs, cgroup_budget; stubs for Windows / no-mmap),
  src/llama-model-loader.cpp, tests/test-mmap-populate-budget.cpp, tests/CMakeLists.txt.
- Switch: UNSLOTH_MMAP_POPULATE=1 (default OFF on this fork; the pin is default on with LLAMA_MMAP_POPULATE=0 to
  disable, which still forces it off here). Output is unchanged; gated because it changes load-time RAM residency on
  hosts with no swap (DaServer/MS02 memory incidents).
- GPU verify: load a model with lazy-read tensors with UNSLOTH_MMAP_POPULATE=1: log "file N: populated X MiB of Y MiB
  tensor data in K runs" or "not populating ... over the RAM budget"; compare load time and first-prompt latency with
  the switch off; RSS stays below the budget. Run test-mmap-populate-budget (CPU only).
- Status: compile-checked only.

## Unsloth #470 - multi-row MUL_MAT_ID dots for few-row experts on AVX2 (UNSLOTH_MMID_MULTI, default OFF)
- Source: unslothai/llama.cpp PR #470, pinned fb5d0fb885c9455563a767073b6f89ad2ad88212 (base 800ae7e23, in v1.1.1).
- Behaviour: when an expert of CPU MUL_MAT_ID gets 2+ rows in a chunk (spec drafts / MTP verify, short prompts, the CPU
  share of a partially offloaded or cached MoE layer), each weight row is decoded once and dotted with up to 8 rows;
  every column runs the single-column AVX2 kernel's instruction sequence, so results are bitwise equal to one vec_dot
  per row. One row, the reference backend (use_ref, test-backend-ops) and non-AVX2 builds keep the per-row loop.
- Overlap with the fork: our GGML_CPU_MMID_MULTIROW _mr kernels (default off) already cover IQ2_XXS, IQ2_XS, IQ2_S,
  IQ3_XXS, IQ3_S, IQ4_NL and Q2_0. Only the pin's kernels for the missing types were taken: Q5_0, MXFP4, Q4_K, Q5_K,
  Q6_K, IQ1_S, IQ4_XS. Our single-column x86 kernels for those 7 types are byte-identical to the pin's base, so the
  pin's bit-identity argument holds on this tree. Dispatch order in mul_mat_id_one_chunk: GGML_CPU_MMID_MULTIROW path
  (its types) -> UNSLOTH_MMID_MULTI path (the 7 types) -> per-row loop. The tiled MMID path (GGML_CPU_TILED_MM) still
  takes profitable experts first. The fused MMID+GLU and flat paths call the same one_chunk and get it too.
- Files: ggml/src/ggml-cpu/arch/x86/quants.c (7 *_multi kernels + ggml_cpu_vec_dot_multi), ggml/src/ggml-cpu/quants.h,
  ggml/src/ggml-cpu/ggml-cpu.c (one_chunk gains use_ref; env read in ggml_cpu_init), tests/test-backend-ops.cpp
  (few-row MUL_MAT_ID eval cases for the 11 pin types, expert-shaped perf cases). The pin's tests/test-mmid-multi.cpp
  is not added (it carries an AGPL-3.0-only header); it was compiled out of tree and run as a check (below).
- Switch: UNSLOTH_MMID_MULTI=1 (default OFF on this fork; the pin is default on with GGML_CPU_MMID_MULTI=0 to disable,
  that name is not read here). Output is bit-identical by construction and by the CPU check below; gated anyway so the
  default CPU MoE path stays unchanged until a model-level check.
- CPU check done on MS02 (container, E-cores 16-23, no GPU): pin's test-mmid-multi (all 12 types, K 256/2048/2880,
  1-9 rows per expert, shared src1) passes bitwise with the switch off, on, and on together with
  GGML_CPU_MMID_MULTIROW=1. MUL_MAT_ID 2560->640, 8 experts x 8 used, 8 threads, output hashes identical off/on:
  2/4/7 rows per expert Q4_K 1.33x/1.52x/1.41x, Q5_0 1.46x/1.78x/2.23x, Q6_K 1.30x/1.62x/1.72x, IQ4_XS 1.29x/1.71x/
  1.79x, MXFP4 1.19x/1.43x/1.32x; 1 row unchanged.
- GPU verify: test-backend-ops -o MUL_MAT_ID (new few-row cases, SYCL vs CPU, switch off and on: the CPU reference
  uses use_ref so it is unchanged). End to end: a MoE preset with CPU experts (moe-cache-cpu-share > 0 or -cmoe) and
  MTP/spec drafting, temp 0 text identical with UNSLOTH_MMID_MULTI=0/1, decode tok/s higher with it on.
- Status: compile-checked only (plus the CPU check above).

## Unsloth #459 - one task for small copies (no switch)
- Source: unslothai/llama.cpp PR #459, pinned 526d2e4e4e9ae4ab4af39d5f83e8f20420093711 (base 171527522, in v1.1.1).
- Behaviour: ggml_get_n_tasks gives CPY, DUP and CONT one task below 4096 elements (as GET_ROWS already does), so a
  CPU split made of tiny copies (e.g. draft-step anchor ids) no longer wakes the whole thread pool. Larger copies keep
  every thread. Because every graph thread still runs every node, the CPY/DUP scratch (one F32 row per thread, for
  quantizing / F16<->BF16 / F32<->I32 copies) is now sized with the plan's n_threads instead of the node's n_tasks
  (same size as before for copies of 4096+ elements).
- Files: ggml/src/ggml-cpu/ggml-cpu.c. No fork change in this area (our ggml_get_n_tasks / graph_plan CPY code was
  upstream's).
- Switch: none. Copies are element-wise and quantizing copies quantize each row on its own, so the result does not
  depend on the thread count (bit-identical); only scheduling changes.
- GPU verify: test-backend-ops -o CPY / DUP / CONT (SYCL vs CPU) pass; MTP / spec-decode tok/s on a preset whose
  draft graph has a small CPU split is equal or higher; plain decode/prefill unchanged.
- Status: compile-checked only.

## Unsloth #395 - inkling2_loop also loads the earlier looped inkling2 layout (no switch)
- Source: unslothai/llama.cpp PR #395, pinned d4914d3e02202b7556b4aa905e50d2c476b5f9a0 (PR delta taken as
  `git diff a386950136 d4914d3e02`; base a386950136 is in v1.1.1, the delta applied cleanly).
- Behaviour: an `inkling2` GGUF that carries the loop signature (`inkling2.loop.core_start`, `core_end`, `num_loops`,
  `gate_rank`, one block per layer visit) is built as `inkling2_loop` in legacy mode: per-visit hparam arrays folded to
  the physical layers, loop-control tensors read under the earlier names (`blk.N.loop_{attn,k,v,mlp}_{down,gain,forget}`),
  the two global message queries (`loop_res_query`, `loop_kv_res_query`) assembled per core layer in the graph.
  Non-looped `inkling2` files and native `inkling2_loop` files are unchanged.
- Files: src/llama-arch.cpp/.h (2 KV keys, 14 tensor names), src/llama-model.cpp (arch redirect),
  src/models/inkling2-loop.cpp, src/models/models.h, tests/test-llama-archs.cpp (legacy "Looped" config).
- Switch: none. Only files that failed to load before ("blk.24.attn_q.weight not found") take the new path.
- GPU verify: load a root looped Inkling 2 file (e.g. UD-IQ1_S / UD-Q4_K_XL from unsloth/Inkling-2-*-GGUF): log shows
  arch inkling2_loop; llama-perplexity KLD vs the same weights in the inkling2_loop layout = 0. Live presets
  (Inkling-2-Mini-UD-Q4_K_M) load and answer as before. test-llama-archs -a inkling2 (CPU) passes the Looped config.
- Status: compile-checked only.

## Unsloth #385 - chunk the Inkling 2 relative-bias attention over query rows (UNSLOTH_INKLING2_BIAS_CHUNK, default OFF)
- Source: unslothai/llama.cpp PR #385, pinned 81d72fc723924a066fedd2e6c5daac97b7128c79 (base aa631e031, in v1.1.1;
  applied cleanly).
- Behaviour: when one attention call's relative bias would exceed 2^29 elements for a full cache, the query rows are
  split into whole 64-row tiles (max 64 chunks); each chunk gets its own bias + attention call (the first stores K/V,
  later ones read the cache) and writes into one preallocated output. build_attn(rel) takes `i_row` (first mask row)
  and views the mask/distances once per graph (self_rel_pos_dev). Avoids GGML_ASSERT(s2 <= UINT32_MAX) and the compute
  buffer growth at very long contexts when the dense bias is materialised (non-FA path).
- Files: src/models/inkling2.cpp, src/models/models.h, src/llama-graph.cpp/.h, src/llama-kv-cache.cpp/.h
  (llama_kv_cache_context::get_size()).
- Switch: UNSLOTH_INKLING2_BIAS_CHUNK=1 (default OFF). Off: the graph is exactly the pre-port graph. On: below the
  budget nothing changes; above it the attention is split, which is not proven bit-identical (different FA tiling).
  With our SYCL indexed-bias FA path (f16deb010) the dense bias is not built, so the switch is only useful without FA.
- GPU verify: Inkling-2-Mini, -fa off, ctx >= 128K, long prompt: no s2 assert and smaller compute buffer with the switch
  on; with -fa on (indexed bias on SYCL) temp-0 text identical off/on; test-backend-ops -o FLASH_ATTN_EXT / CONCAT /
  CPY / SET_ROWS pass.
- Status: compile-checked only.

## Unsloth #397 - keep the DSpark fuse weights F32 in llama-quantize (no switch)
- Source: unslothai/llama.cpp PR #397, pinned 1895b6e1e8082267772b26432bf593b34e2d842f (one hunk, applied cleanly).
- Behaviour: llama-quantize leaves `dspark_fuse.weight` of a DFLASH-arch (DSpark) drafter F32 (it is 8 wide: Q8_0 fell
  back to F16, which soft_max rejects).
- Files: src/llama-quant.cpp.
- Switch: none (quantizer only; inference of existing files unchanged).
- GPU verify: re-quantize a fused DSpark drafter to Q8_0 and check `dspark_fuse.weight` stays F32 (gguf-dump); it loads
  and drafts.
- Status: compile-checked only.

## Unsloth #405 - Inkling 2 DSpark with both drafter layouts (+ DSpark speedups)
- Source: unslothai/llama.cpp PR #405, pinned d01a4ebffc1862a3fa71cd87beb82abebef05a50. Upstream ggml-org#32218 (the
  markov_ctx / new drafter layout) is already in v1.1.1 as 33aeb17f85, which is an ancestor of the PR base a386950136,
  so the PR delta (`git diff a386950136 d01a4ebff`) is only the unsloth part: the fused 0a9105de4 drafter path
  (f3f23a624, b5ed9f284) and the speedups b14ca2b84, b9ed0a57c, 5cd9d2c8b, 2426cc55c, 92c30ecff, 440145f16.
  Applied with 3-way merge; conflicts resolved in src/llama-context.cpp/.h (kept our SSD/CPU-sink destructor and
  reserve helpers, added sched_select/sched_slots_free), src/llama-hparams.h (kept n_vocab_out_impl), and
  tools/server/server-context.cpp (kept the b50-link synchronize_status and the VBATCH llama_ssd_verify_commit block;
  use_ckpt_tgt moved up as in the pin).
- Behaviour:
  - Fused (published, padded-vocab) Inkling 2 DSpark drafters, e.g. dspark-Inkling-2-Mini-Q8_0.gguf with
    `dspark_hidden_out.weight` / `dspark_fuse.weight`, now load and draft (LLAMA_DFLASH_VARIANT_DSPARK_INKLING2,
    3*n_embd draft state, sampled ids/probs output buffers, block-layout validation in decode). Drafters with
    `markov_ctx_norm` keep upstream's path; generic DSpark/DFlash unchanged. Mixed-layout / no-SWA fused drafters are
    refused at load. Warmup/probe decodes of the fused drafter get no dummy state.
  - 2426cc55c: an all-greedy DSpark rnn block follows the argmax and skips the draws (same tokens; separate graph
    for reuse). No switch.
  - 440145f16: the server runs the speculative process() of a batch inside the target decode's yield and reads the
    DSpark context features at the end of post_decode() (common_speculative_process_async / common_speculative_sync);
    the pre-verify sampler clone is only taken when a checkpoint restore can happen. Drafted/verified tokens unchanged
    per the pin; no switch. llama_get_sampled_* getters use synchronize_sampling() (sync once per decode).
- Switches (all default OFF, new):
  - UNSLOTH_DRAFT_SCHED_SLOTS=1 (b9ed0a57c): a draft context (MTP, DFlash, DSpark, EAGLE3, ...) keeps one scheduler and
    graph results per graph kind (embd/token input x encoder/decoder) so feature injection and draft decode stop
    evicting each other's graph. Off by default because each kind adds a compute buffer on the device; never used with
    the fork's SSD runtime or CPU sink (their scheduler hooks attach to one scheduler).
  - UNSLOTH_DRAFT_UBATCH_AUTO=1 (b14ca2b84): a block drafter without --spec-draft-n-ubatch gets n_ubatch =
    max(64, n_parallel*(block_size+1)) when smaller than the target's.
  - UNSLOTH_DRAFT_THREADS_AUTO=1 (5cd9d2c8b): a fully offloaded block drafter without -td/-tbd runs its CPU splits on
    one thread (threads_set flag added to -td/-tbd parsing in either case).
  - UNSLOTH_REJECTION_FAST=1 (92c30ecff): rejection verification reads the candidates unsorted and indexes q by token
    id; changes which token a given uniform picks (same distribution), hence gated.
- Files: common/arg.cpp, common/common.cpp/.h, common/sampling.cpp, common/speculative.cpp/.h, include/llama.h,
  src/llama-arch.cpp/.h, src/llama-batch.cpp, src/llama-context.cpp/.h, src/llama-hparams.h, src/llama-model.cpp/.h,
  src/models/dflash.cpp, src/models/dspark.cpp, src/models/models.h, tools/server/server-context.cpp.
- GPU verify: llama-server with Inkling-2-Mini-UD-Q4_K_M + --model-draft dspark-Inkling-2-Mini-Q8_0 (published fused
  layout) at --spec-draft-n-max 2/3: loads (no "wrong shape"), temp-0 text identical to no-draft, acceptance logged;
  a mainline-layout drafter (markov_ctx_*) also loads. -np 2/4 with 4 concurrent requests completes. Then each switch
  one at a time: SCHED_SLOTS (tok/s up, memory breakdown shows extra compute), UBATCH_AUTO (draft compute buffer down at
  long ctx), THREADS_AUTO (draft step time down), REJECTION_FAST at temp 1.0 (acceptance rate statistically equal).
  Also re-check a qwen4 MTP preset (draft-context path shared) is unchanged with all switches off.
- Status: compile-checked only.

## Unsloth #386 / #431 - skipped
- #386 (banded flash attention for the relative bias) and #431: their kernels are CUDA/Metal only. #385 and #405 did
  not need any backend-generic graph part of #386, so nothing was taken.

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
