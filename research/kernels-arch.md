# Kernel / architecture research: momoe, machx-inference-engine, exl3xpu

Date 2026-11-12. Read-only; shallow clones in `~/noevia-work/autoengine/vendor/`. Nothing built or run. All three repos exist.
Line counts are `wc -l` over the files named.

| repo | clone | HEAD SHA | licence (SPDX) |
|---|---|---|---|
| aflin/momoe | vendor/momoe | fbcfbe612a0a0c8bb414dec57b33d6478da15b01 (2026-11-11) | MIT. Top `LICENSE` holds Strata's (c) Niko1221 plus Aaron Flin's. Per-dir: `src/metal/ggml`, `sycl/third_party/ggml` MIT; `third_party/project-maya` MIT; `sycl/include/dpct` Apache-2.0 WITH LLVM-exception (80 file headers); some ggml-sycl headers Apache-2.0. Per-file SPDX in `src`/`sycl`: 40x MIT. No GPL/LGPL in momoe itself. |
| wormley/machx-inference-engine | vendor/machx-inference-engine | d91c08e1e07ea07c72d16ad80b70d58f81bb5358 (2026-10-29) | Apache-2.0 (full text in `LICENSE`, boilerplate left unfilled). No SPDX headers. `THIRD_PARTY_LICENSES.md`: httplib and nlohmann MIT; `src/loaders/quantize_q4k.cpp`, `quantize_q6k.cpp`, `include/ie/dequant_ref.hpp` are ggml-derived (MIT, attribution required, import path only). The clone's own README links `Red-Weasel/machx-inference-engine`, so the repo may be a mirror. |
| alpha2beta/exl3xpu | vendor/exl3xpu | 98ad9a80f7590b585888a5bc7d8b6101e26f12b4 (2026-10-27) | MIT. LICENSE names (c) 2026 0xSero only, and `pyproject.toml` says MIT. No SPDX headers. `csrc/exl3_esimd.h` says codebooks are "bit-exact with exllamav3" (turboderp, MIT upstream) but has no exllamav3 notice. Add it if the decode code is copied. |

Naming caveat: the task calls the baseline "Strata SYCL port that has qwen35moe kernels". In momoe it is `sycl/` (Strata 0.1.39, from PR #423 by maxfridbe) and it serves **qwen4exp (Flash-Next / Coder) only**. Qwen3.6 / qwen35moe lives in `src/qwen35/` (`q36_engine.cu` 3969, `q36_kernels.cuh` 399, `q36ref.cu` 832 lines) and is NOT in the SYCL port (`docs/INTEL.md` models row: Coder IQ1_M and Flash-Next only). The qwen35moe op coverage on SYCL that does exist is in ggml-sycl (see 1.4).

## 1. momoe

### 1.1 Families and how they are abstracted

momoe has FOUR engines, split by where the code lives:

| engine | files | lines | families |
|---|---|---|---|
| Strata engine (`momoe`, CUDA) | `src/core` 63 files 32,610; `src/kernels` 78 files 25,971; `src/prefill` 42 files 26,261; `src/program` 20,330; `src/qwen35` 5,317; `src/spec` 992 | ~112k | Qwen3.8-Flash-Next (qwen4exp) and variants; Qwen3.6 family (`src/qwen35/q36_engine.cu`) |
| Strata DeepSeek engine `strata-dsv41` | `src/dsv41` 40 files, 26,941 | 26.9k | DeepSeek-V4.1-Flash on PC |
| **momoe-cuda / momoe-metal** (MoMoE's own) | **ONE file** `src/metal/momoe_metal.cpp` 8,340 lines, on a vendored ggml (`src/metal/ggml`) | 8.3k | qwen35moe (Qwen3.6-35B, Ornith-1.5, KAT), qwen4exp, nemotron_h_moe (Bolt, Lightning), glm5-next (GLM-5.3-Flash), lfm2moe (LFM2.5), flint, gemma4, bailingmoe3 (Ling-3.0-flash), deepseek41, mimo2 (MiMo-V2.5/2.6), minimax-m3 |
| `sycl/` Strata port | see 1.4 | 115k | qwen4exp only |

Abstraction in momoe_metal.cpp: **one shared runtime, no per-family engine**. `load()` (line 1444-2480, ~1,040 lines) whitelists the arch string (1451-1452) and sets boolean flags on `Model` (`m.qwen4, m.nemo, m.glm5, m.mimo, m.mm3, m.flint, m.lfm, m.gemma4, m.ling, m.ds41`, lines 1455-1464; several families chain, e.g. mimo and mm3 imply flint implies lfm). Per-family geometry checks are inline `die("<family>: ...")` calls. Then `build_forward()` (5694-6040) emits the ggml graph per layer with flag branches, and per-family helpers sit beside it:

| logic | location | approx size |
|---|---|---|
| shared pool/cache/readers/prefetch/stage/nostall/mailbox | 286-760 (structs), 2480-3520 | ~1,500 |
| per-family loaders | inside `load()` 1444-2480; `load_mtp_qwen4` 1046, `load_dspark` 1132 | ~1,040 |
| shared graph ops (norm, GLU, hc_combine, PLE rows) | 3525-3830 | ~300 |
| LFM conv layer / MiniMax sparse attn / Flint down-scale / Gemma router | 4184, 4260, 4332, 4542 | ~600 |
| GLM KDA layer | `glm_kda_layer` 4717 | ~165 |
| DeepSeek-V4.1 (rope, engram, compressor, draft) | 5046-5370, `ds_draft_build` 6040 | ~600 |
| decode graph cache / forward / forward_once | 5430-5590, 6210-6600 | ~700 |
| serve loop + CLI | 7346-8340 | ~1,000 |

Family logic is entangled with the shared pool code (flags checked inside `make_resident`, `forward_once`). Adding or isolating one family means reading all ~8k lines. Per-family numbers are thin: the README table lists 22 model rows; correctness is checked against llama.cpp (KL), with results in `bench/results/*`.

### 1.2 Prediction-filled expert cache (VRAM / RAM / SSD)

Two implementations.

(a) MoMoE engine, `momoe_metal.cpp`: `struct Group` (289-304) holds slot tensors `t[3]` (gate/up/down, `[ne0,ne1,n_slots]`), a `stage[3]` staging copy for big batches, `owner[slot]->layer*n_expert+expert`, `used[slot]` clock, `left[]` atomics (parts still being read), `by_prefetch[]`. `struct Pool` (306-345) has `slot_of[layer*n_expert+expert]` (residency table), `freq[]` and counters. One Group per quant-shape combination (Strata's per-layer-quantised Flash-Next files give ~10 groups).
- Replacement `take_slot` (2480): LFU with use counts halved every 64 tokens, recency as tiebreak, `MOMOE_POLICY=lru` option. Slots of the layer being computed and unconsumed predictions (`used+12>clock`) are pinned.
- Prediction `prefetch` (2848): the top-k of THIS layer's router is also run through the NEXT layer's router on this layer's hidden state; those experts are read in the background by `Readers` (402-520, pool of 8 threads, `pread` / O_DIRECT into pinned or device buffer, `cudaMemcpyAsync`). `MOMOE_PREDICT2` looks two layers ahead, `MOMOE_PREDICT_K` truncates.
- Tiers: VRAM pool; RAM = GGUF in page cache or `CpuExperts` (526-760) computed on the CPU alongside the GPU (`--hybrid`, `hybrid_resident` 2888, auto-trial picks CPU vs copy); SSD = direct reads. `make_hpool` 6808 = second-card "helper tier".
- Sync model: ggml scheduler callback `eval_cb` (3368) stops after each layer's `topk-N` node, `make_resident` (2553-2770) fills missing experts, then resumes. Metal uses a patched ggml with GPU pause points (`patch_ggml_pause.py` 191 lines, ~110 us per pause). `--nostall sub|drop` is an opt-in mode that routes only among resident experts (changes outputs; KL 0.02-0.12), with `mb_*` / `rmb_*` mailboxes (3020-3300: device polls mapped host flags).
- Measured: README 94-98% hit rate, Ornith-35B IQ4_XS 128.8 tok/s on a 4070 Ti (12 GB) with MTP vs llama.cpp 77.8 with its MoE cache.

(b) Strata engine (CUDA, also copied into `sycl/`): `src/core/expert_cache.cpp` 914 (`sycl/src/core/expert_cache.cpp` 1,059), header `include/strata/core/expert_cache.hpp` 282: slot storage plus `(layer,expert)->slot` residency table, static profile `profile.bin` ("STRP", ranked by routing frequency, `tools/make_profile.py`), adaptive swaps (`--adapt-every/--adapt-swaps/--adapt-decay`), VRAM-elastic segmented cache (cuMem*, `vmm.cpp`), `--resident-budget-gib` for RAM, `STRATA_LOOKAHEAD` router look-ahead + `STRATA_IO_PREFETCH` (pread of predicted experts into page cache). `expert_source.cpp` 6,667 (`sycl/src/core` 3,647) does the arena/source/GGUF reads. Algorithm is documented in `docs/DETAILS.md` (2,291 lines) and `docs/paper/Strata-Paper.pdf`.

### 1.3 MTP draft layer

- MoMoE engine: `MtpGraph` (6970), `mtp_graph()` cache (4 reusable graphs, LRU), `mtp_forward()` (~7010-7200), `load_mtp_qwen4` (1046), `load_dspark` (1132, DSpark drafter for GLM/DeepSeek/MiniMax). Draft head over a reduced vocab (`--draft-vocab`, 40K tokens, 2.9 ms vs 7-12 ms for full head). Verify = one window of T tokens; the DeltaNet state is copied aside (`save_state/restore_state/rollback` 6878-6935) and re-run on failure. Windows cost 40 ms + ~11 ms per extra token (Metal; pauses paid once). `--spec-min-p` gates drafts. It states llama.cpp's own MTP accepts only 13-34% on the same file.
- Strata: `src/core/mtp.cpp` 2,128 (SYCL copy 1,993), `include/strata/core/mtp.hpp` 341, Q8_0 MMVQ projections, all 512 draft experts resident (708 MB), dense attention in the draft. `spec/` 992 lines (probabilistic acceptance: `spec_prob.hpp` 160).

### 1.4 Backend split and SYCL port effort

Counts (excluding vendored ggml and dpct):

| piece | lines |
|---|---|
| CUDA device code `.cu/.cuh` (Strata) | 85,852 |
| Host C++ `.cpp/.hpp` in `src`+`include` (mostly tests/benches, includes the engine host code) | 140,264 |
| `src/metal/momoe_metal.cpp` (the engine on ggml) | 8,340 (CUDA-specific lines: ~178 grep hits for cuda/MOMOE_CUDA; 64 preprocessor branches) |
| Metal shaders `metal/kernels` 24 files | 6,493 (host `metal/src` 2,041) |
| `sycl/` port: `.dp.cpp` device (dpct-migrated CUDA) | 50,585 |
| `sycl/` port: host `.cpp` migrated + parity/bench programs | 59,179 |
| `sycl/include/dpct` helper | 37,660 |
| ggml-sycl backend inside `src/metal/ggml/src/ggml-sycl` | 36,104 (`ggml-sycl.cpp` 8,226; `mmvq.cpp` 3,255; `mmq.cpp` 2,692; `fattn-dpas.cpp` 722 with 53 joint_matrix/dpas hits; `gated_delta_net.cpp` 366; `ssm_conv`, `ssm_scan`, `topk-moe`, `dsv4-hc` present) |

Two routes to run a momoe family on Intel:

Route A: `momoe_metal.cpp` against ggml-sycl. This reuses all the family graph code unchanged because it is expressed as ggml ops. Required changes: the backend-init lines 1330/1430/1434/2210/2456 (`ggml_backend_cuda_*` -> sycl), `cudaMemcpyAsync` in `Readers::to_device` (457) and `make_resident` (2585, 2629), `cudaHostAlloc` mapped mailboxes (3153, 3268; only for `--nostall`/mailbox mode), host-mapped pool `ggml_backend_cuda_buffer_from_host` (1330; replace with a sycl USM-host buffer), and CUDA-graph reuse (`reuse_backend_ok`, 6186; off for SYCL, so decode loses graph replay and pays launch overhead). Pause path stays on the CUDA-style scheduler callback (`eval_cb`). Expect 1-2 engineer-weeks to compile and run qwen35moe (Ornith/Qwen3.6) on ggml-sycl, +2-3 weeks to make the pool/staging/readers fast (USM pinned copies, async queues, no device-lost). Kernel speed is llama.cpp-SYCL class: INTEL.md says ggml-sycl runs the same GGUF at ~1/3 of Strata's SYCL engine (23-25 vs 78 tok/s on B70 for the Coder).

Route B: port a family's host logic into the Strata SYCL engine (the kernels exist only for qwen4exp). Strata hard-codes geometry (`compiled_geometry_mismatch` in `family_layout.hpp`, 285 lines) and each family needs its own forward program (`sycl/src/program/generate.cpp` is one 13,496-line file; `verify.cpp` 4,165; `layer.cpp` 1,741; `prefill.cpp` 5,113). Qwen3.6/qwen35moe has no SYCL kernels yet, only CUDA (`q36_engine.cu` 3,969 + `q36_kernels.cuh` 399 + `q36ref.cu` 832 = ~5.2k), so Route B for qwen35moe = a dpct migration of those (fixups required: the dpct run produced ~1,400 advisory notes and a `fixups.py` fix list for qwen4exp). Estimate 6-10 engineer-weeks per family for parity-tested decode+prefill, +3-4 weeks to reach 70% of CUDA speed. If the "SYCL engine with qwen35moe kernels" is a different (own) engine, then what transfers is the pool/readers/prefetch/MTP-window logic (~3-4k lines of backend-agnostic C++ in momoe_metal.cpp: 286-760, 2480-3520, 6970-7200) plus the family loader (~200-400 lines per family) and graph builder (150-600 lines per family): estimate 2-4 weeks for the host logic of ONE family on top of existing kernels, if the engine has an MoE-grouped GEMV and a per-layer router hook. Main risk: momoe's cache assumes a callback between router and expert GEMM; on SYCL that needs a host wait (`queue.wait` ~55 us per layer per machx/exl3 measurements) or a device-side mailbox.

Platform note: only `sycl/` has Intel `esimd_dpas_probe`, `esimd_moe` (1,052 lines, int8 DPAS 8x16x32, Xe2 only: `STRATA_SYCL_I8_ESIMD`, built for `bmg*`/`lnl*` AOT), `xmx_moe.dp.cpp`, `qsa_prompt_attn_xmx.dp.cpp`. INTEL.md reports XMX expert GEMM variants for Battlemage 11-15% slower than dequant + oneMKL, and `STRATA_EXPERT_XMX` parked (1.4-3x slower). B50 data point in `docs/INTEL_ARC.md`: Arc Pro B50 16 GB runs Coder IQ1_M at ~23 tok/s, IQ2_XS ~25-27 tok/s (community, vs 70-78 on B70).

## 2. machx-inference-engine

Source: ~152k lines in `src` and `include`; `src/model` 56,595, `src/ops` 41,096, `src/engine` 12,131, `src/core` 4,156, `src/loaders` 3,771, `src/server` 2,684, `src/tokenizer` 2,849. C++20 / SYCL (icpx, Level Zero), no llama.cpp fork, no PyTorch. OpenAI server `ie serve` (`src/server/openai_server.cpp` 828), supervisor, request lanes (`src/engine/lanes_serve.cpp` 1,283).

Architectures (README "Supported architectures"; each family has its own `src/model/<fam>*.cpp` plus engine, no shared graph IR): qwen35/qwen35moe incl. Qwen3.8-27B and 35B-A3B (`qwen35moe_split.cpp` 2,142, `qwen35_split.cpp` 3,065, `qwen35_tp.cpp` 1,311, `qwen36.cpp` 2,429, `qwen35_dense.cpp` 2,548); Qwen3.8-Flash-Next `qwen4exp.cpp` 4,996; qwen3moe, qwen3next 1,158; DeepSeek-V4 / V4.1-Flash (`deepseek4.cpp` 5,717, `deepseek41_*` ~15 files, 2,310 forward); GLM-5.3-Flash `glm5next.cpp` 5,440 (GLM-5.2 experimental); MiMo-V2.6 `mimo26*.cpp` (forward 1,145, engine 1,436); gpt-oss, Gemma-4, Laguna S 2.1, Inkling, Hy4 (4,018, experimental), dense llama/qwen/phi3/granite. Note "Qwen3.8" in the README means qwen35/qwen4exp class models.

Quant formats: GGUF Q4_K/Q5_K/Q6_K/Q8_0 (own SOA repacks `gemv_q4_soa`, `gemv_q6_soa`, `gemv_q8_soa_batched_v2`, c32 int-dot `gemv_kq_c32`), Q4_0, Q5_1, Q2_0, Q1_0, IQ3_XXS, IQ raw (`gemv_iq_raw`), MXFP4 (`gemv_mxfp4`, `cpu_moe_mxfp4`), FP8 (`gemv_fp8`, FP8-resident dense), EXL3 decode (`gemv_exl3.cpp`, `core/exl3_decode.cpp`), AWQ/GPTQ/EXL3 import (`ie import`, `src/loaders/awq.cpp`, `hf_import.cpp`). Notably no IQ1_M/IQ2_XS/IQ4_XS/Q3_K paths comparable to Strata's `iq_kernels.dp.cpp` (6,122 lines); check before relying on K-quant-plus-IQ GGUFs.

Matrix-engine kernels (no ESIMD `xmx::dpas` outside one file; joint_matrix is the main route):
- GEMM fp16: `gemm_fp16.cpp` 417 (joint_matrix, BM=BN=128, BK=16, SG 16, 4 M-repeat x 2 N-repeat per SG, 16 SGs/WG = 256 items). oneDNN fp16 matmul (`gemm_onednn.cpp`, `gemm_onednn_b48.cpp`, `onednn_scratch.cpp`) for prefill projections, stub for non-Intel. Its comment says own gemm_fp16 reaches 33.5 TFLOPS (18% of peak) and oneDNN is used where it counts.
- Q4_K weight GEMM: `gemm_q4k_xmx.cpp` 1,263 (joint_matrix TM8 TN16 TK16, BM up to 16, BN=64 x BK=256, 4 SGs, SLM 44 KiB; fused gate+up variant 80 KiB = 1 WG per Xe core). `gemm_q4k_esimd.cpp` 326 (xmx:: esimd experiment), `gemm_q4k_dpas.cpp` 369 (W4A8 grouped expert MoE via int8 DPAS 8x16x32, exact int32 accum, gate+up dual from one slot, M<=16, "v0 scope").
- MoE: `moe_fused.cpp` 1,974 (N_PER_WG=16/32 x SG16, M_TILE 16, grouped fused GEMV + SLM), `gemv_qk_grouped_moe.cpp` (one launch for all <=8 experts, bit-identical to sequential), `moe_q8*.cpp` (Q8_0 dp4a-native; "bmg-g31 ISA" tuned), `deepseek4_experts.cpp` 2,023 (joint_matrix), `gemv_hy4_grouped_moe`, `moe_gemma4`, `moe_qwen3`. Expert streaming tiers: `core/expert_stream.cpp` 1,943 (VRAM / pinned host / NVMe).
- Attention: `attention.cpp` 5,573 lines (fa2 decode, `fa2_decode_xmx` (1195), `fa2_rows_xmx_`, int8-KV decode, fa2 prefill/tile/GQA/regtile/XMX variants (5302), gptoss, gemma variants). `deepseek4_attn_xmx.cpp` 471, `deepseek41_attn_xmx.cpp` 368, `mimo26_ops.cpp` 712 (split-K decode, XMX prefill, sinks), `q35_xmx_decode.hpp` (head_dim 256 decode, from 4K ctx, +38% 35B at 32K), `deltanet.cpp` 1,172.
- Multi-GPU: layer split / pipeline across N cards, opt-in tensor parallel (`*_tp.cpp`, `IE_DS41_TP=1`), P2P via shared L0 context (`gpu_p2p_shared_context`), two-card lane pipe, `ie supervise`.

BMG-G31 (B70: 32 Xe2 cores, 256 XMX, 32 GB) specifics that must be retuned for BMG-G21 (B50: 16 Xe2 cores, 8 XMX + 8 vector engines each = 128 XMX / 128 EUs, 16 GB, ~224 GB/s class; confirm with `sycl::info::device` at runtime):
- Name gate: `kGpuNameFilter = "B70"` (`include/ie/memory_plan.hpp:23`), `FleetAllocator.init(..., "B70")` in ~8 places in `engine.cpp`, `preflight.cpp:107` (override `IE_GPU_FILTER`); `deltanet.cpp:152-167` `b70()` and `deepseek4_attn.cpp:1764` select tuned kernels only if the name contains "B70". A B50 would silently get untuned paths, or be skipped. Fix: replace by core-count query.
- Work-group counts sized to 32 Xe cores (comments in `attention.cpp:91-101, 1172, 1918, 3414`; `deepseek4_experts.cpp:185`; "24 Xe cores" for the 35B-A3B too; `gemv_q2_0_soa.cpp:768`). On 16 cores each wave halves; splits-K and grid sizes such as `g_target_threads` (n/a here), `N_PER_WG=32` (H=2048 -> 64 WGs, 2.7 per core on B70, 5.3 on B50 so fine), 48 DeltaNet heads on 24 cores, will want rechecking.
- SLM/occupancy: assumes 192 KiB (comments say 128 KB cap per WG; 192 KB per Xe core on B70; same on G21 since both are Xe2 cores), so tile sizes (44/80 KiB, 64 KB flash) are likely portable. Register pressure: "~28-32 BMG spill cliff" in attention DPL=16/KVPL=1 also holds on G21 (same ISA).
- Roofline-driven choices: memory-bound decode kernels were tuned against B70's ~608 GB/s; B50 has ~224 GB/s, so int-dot/SOA decode kernels (ALU-bound at B70) will be bandwidth-bound on B50, which changes ranking of "more columns per subgroup" variants (`V2D_NB_GU`, `V2D_NB_DN`). Prefill/XMX tile choices (BM=128 BN=128 gemm_fp16, BN=64 Q4_K) are cache/SLM-bound and should port, but need an autotune sweep.
- ESIMD block-2D tile loads are "UNSAFE on BMG-G31: DEVICE_LOST" (`IE_ENABLE_UNSAFE_BMG_ESIMD_EXPERIMENTS`, `ops.hpp:1178`); don't assume G21 behaviour.
- Compiler/driver pins (icpx 2025, IGC 2.36.x, SLM atomics silently lose updates in `deepseek4_topk_radix.cpp:15`) are stack-specific.

Verdict: as a BASE it is usable only as a whole engine, not a library: families are separate monoliths (56k lines in `src/model`), ops are free functions taking raw USM pointers (`include/ie/ops.hpp` 2,503), no backend/graph abstraction, B70 name-gated, mostly bit-exact-vs-reference tested (`tests/`). Apache-2.0 means it is reusable as code. Best use here is a KERNEL SOURCE: (1) `gemm_q4k_xmx.cpp` + `gemm_q4k_dpas.cpp` (Q4_K GGUF MoE prefill on XMX, joint_matrix), (2) `gemv_qk_grouped_moe.cpp` / `moe_q8_decode_v2.cpp` (grouped MoE decode, 1 launch per layer), (3) `fa2_*_xmx` attention incl. head_dim 256 decode, (4) `gemm_onednn.cpp` wiring. Each kernel pulls in `ie/ops.hpp`, `kernel_profiler.hpp`, `quant_blocks.hpp`, `dp4a_native.hpp`; extraction costs about 1-2 days per kernel.

## 3. exl3xpu

A vLLM 0.26 XPU out-of-tree quant plugin (Python + C++/SYCL torch extension), tested on one B70 (and an Arc 140V for MoE). Source totals 5,992 lines: `exl3xpu/moe.py` 1,853, `csrc/exl3_esimd.h` 938, `csrc/exl3_ops.sycl` 856, `exl3xpu/vllm_plugin.py` 484, `csrc/exl3_moe_gemv.sycl` 366, `vllm_patches.py` 358, `csrc/exl3_moe_grouped_gemm.sycl` 346, `triton_kernels.py` 198, `csrc/fa_esimd.h` 168, `ops.py` 155, `ref.py` 153.

Quant format: **EXL3 (exllamav3 trellis, QTIP-style)**, not GGUF. 16x16 weight tile in K bits (256*K bits = 8K uint32), 16-bit sliding window decoded through codebooks MCG (`cb=1`) / mul1 (`cb=2`); 3INST rejected. Supported (K,cb): {3,4,6} x MCG and {4,6} x mul1. Hadamard-rotated activations (`suh`/`svh` sign vectors, `exl3_had_in_rm`, `exl3_had_out_h`), so the kernels work in the Hadamard domain. Weights are "bit-exact decode, no fp16 weights anywhere". Doc: `exl3_esimd.h:1-17`.

Kernels (ESIMD, Xe2):
- Decode GEMV: `GemvKernel<K,CB,MR,NT,FUSED>` (`exl3_esimd.h:444`, M<=8 rows), split-K, fused input Hadamard -> GEMV -> output Hadamard; launcher `exl3_gemm_small` (`exl3_ops.sycl:268`).
- DPAS GEMM: `DpasKernel<K,CB,MB,NT>` (`exl3_esimd.h:592`) with MB in {4,8,16,24,32,40,48,64} row blocks, `launch_dpas` (`exl3_ops.sycl:99`), `dispatch_dpas` (132). `ReconstructKernel` (869) decodes to dense fp16/int8 for a following oneDNN GEMM; prefill >128 tokens uses `Reconstruct -> oneDNN s8 GEMM` (`exl3_ops.sycl:362-418`, int8 act per-row scale plus static weight scale, 1.89x on all linears, NLL +0.17%).
- MoE grouped decode GEMV: `csrc/exl3_moe_gemv.sycl` 366 lines, P4-02. Interface: unit = (expert, projection-slot), `expert_ids[unit]`, `x_unit_stride` (0 for gate+up sharing the token, Kdim for down), `half|bfloat16` template, ONE launch per projection for all active experts, zero host syncs; T<=4 verify uses the same kernel with T*k units. Measured 0.308 ms per layer-0 MoE forward at T=1 on Arc 140V; MTP k=1 gives 1.14x end to end (24.3 -> 27.7 tok/s).
- Grouped small-M prefill GEMM: `exl3_moe_grouped_gemm.sycl` 346 lines (P4-03), MR=4 tiles, split-K scratch; **only serves T<=64**, slower than the eager loop above (author's finding); T>64 uses the python device-binned loop (`moe.py::_eager_prefill_batched`) at 785 tok/s (12K prompt) on Arc 140V.
- Flash attention ESIMD `fa_esimd.h` 168 (`xmx::dpas<8,8,float,float,fp16,fp16>`, 8 query rows per thread, 16 keys per tile; VNNI loads) and oneDNN Graph SDPA (`exl3_sdpa`, `exl3_ops.sycl:421-540`, ~80-90 TFLOPS at head_dim 256 vs ~65-70 FA2).

GGUF K-quant reuse: no. Trellis decode is a different format; the GEMV structure (grouped launch over expert units, split-K, Hadamard fusion, MR/NT tiling, large-GRF mode) is reusable as design. To use it for Q4_K etc. you would keep the unit/launch/arg-table skeleton and substitute the inner dequant+dot (machx and momoe-sycl already have those). The mtp_moe design (T-token verify = T*k independent M=1 units) is the transferable idea. Also: results are for EXL3 4.0bpw checkpoints only (Qwen3.8-27B dense 91 tok/s C1 on a B70, MTP k=3); there is no EXL3 production MoE number on B70, MoE numbers are from an Arc 140V iGPU.

## 4. Reuse table

Effort scale: S = days, M = 1-3 weeks, L = 4-10 weeks. Gains are expected vs a llama.cpp-SYCL/ggml-sycl baseline on B50-class hardware and are estimates from the repos' own numbers, not measured here.

| component | repo | licence | reuse as code or idea | effort | (a) MoE decode | (b) prefill GEMM on XMX | (c) arch coverage |
|---|---|---|---|---|---|---|---|
| Prediction-driven expert pool (Group/Pool, LFU take_slot, next-layer router prefetch, Readers, stage) | momoe `src/metal/momoe_metal.cpp` 286-760, 2480-3520 | MIT | idea first, code if the engine is ggml-based; both are SYCL-agnostic apart from ~15 `cuda*` calls | M | high when experts exceed VRAM (README: ~1.7-3x llama.cpp MoE cache on a 4070 Ti; 94-98% hit); none if all experts fit | none | none |
| momoe_metal.cpp family graphs (11 families, ggml ops) on ggml-sycl | momoe | MIT | code (Route A) | M to run, L to make fast | low: kernels are ggml-sycl (~1/3 of Strata's SYCL engine) | low (ggml-sycl `fattn-dpas` 722 lines, mmq) | **very high**: 11 families incl. GLM, MiMo, Gemma 4, Nemotron, Ling, LFM, DeepSeek-V4.1 in one file |
| MTP window verify/rollback (`mtp_graph`, `rollback`, draft vocab, spec-min-p) | momoe 6878-7200, `src/core/mtp.cpp` | MIT | idea + code | M | +10-40% decode when drafts accept 85%+ (README: 128.8 vs ~100 tok/s Ornith); loses if each verify pays a pause per layer | none | qwen35moe/qwen4exp/GLM only |
| Strata SYCL engine (`momoe/sycl`, 50 kernels, IQ1_M-IQ4 and K-quant kernels, esimd int8 DPAS MoE) | momoe `sycl/` | MIT + Apache-2.0 WITH LLVM-exception (dpct) | code as whole engine | L to extend to another family (see 1.4) | **high**: 70-78 tok/s Coder IQ1_M on B70 (3x ggml-sycl), 23 on B50 | medium (790 tok/s prompt; its XMX expert GEMM is NOT faster than dequant+oneMKL on BMG) | low (qwen4exp only) |
| Q4_K XMX GEMM + int8 DPAS grouped MoE tiles | machx `gemm_q4k_xmx.cpp`, `gemm_q4k_dpas.cpp` | Apache-2.0 | code (copy + retune) | M | medium for batched verify (M<=16); low for T=1 | medium-high (joint_matrix 8x16x16, BK=256, bit-exact vs reference) | none |
| Grouped one-launch MoE decode GEMV (`gemv_qk_grouped_moe`, `moe_q8_decode_v2`, `moe_fused`) | machx | Apache-2.0 | code | M | **high** for Q4_K/Q5_K/Q6_K/Q8_0 (the only repo with GGUF K-quants + grouped launch); removes ~5 launches x 8 experts per layer | none | qwen3moe, qwen35moe, qwen4exp, gemma4 |
| fa2 decode/prefill XMX attention (head_dim 256, sinks, sliding window) | machx `attention.cpp` + `q35_xmx_decode.hpp`, `mimo26_ops.cpp` | Apache-2.0 | code | M-L (5.5k-line file, many variants) | medium (+38% 35B at 32K ctx) | medium-high | helps qwen35, gptoss, gemma, mimo, deepseek attention |
| Whole machx engine as base | machx | Apache-2.0 | whole product, not a library | L (B70-name-gated; per-family monoliths; no IQ1_M/IQ2_XS) | high on B70 (Qwen3.8-35B-A3B Q5_K_M 87 tok/s, 1 card) | high (Qwen 27B Q8_0 2,962 tok/s on 2 cards) | **high**: Qwen3.5/3.6/3.8, DSV4.1, GLM-5.3, MiMo, gpt-oss, Gemma4, Laguna, Inkling |
| EXL3 ESIMD grouped decode GEMV (`exl3_moe_gemv.sycl`) | exl3xpu | MIT | idea (grouped-unit launch/argument skeleton, T*k verify units, Hadamard fusion); code only for EXL3 weights | S as idea, L as a new GGUF kernel | medium-high as a pattern; no direct use for GGUF | none | none |
| EXL3 DPAS GEMM (`DpasKernel`, MB 4..64) and Reconstruct + oneDNN s8 GEMM | exl3xpu | MIT | idea: int8 activations x static-scale weights, MB row blocking, large-GRF mode | M | none | medium-high (1.89x for linears via oneDNN s8, +NLL 0.17%) | none |
| ESIMD DPAS flash attention + oneDNN Graph SDPA | exl3xpu `fa_esimd.h`, `exl3_sdpa` | MIT | code (small, 168 lines) / idea | S-M | none | medium (80-90 TFLOPS at hd 256) | none |
| B50 (G21) retune | all | n/a | work item | M | decode is bandwidth-bound on G21; expect to retune column-per-subgroup and split-K | re-sweep BM/BN/SG, expect tiles to port | n/a |

Recommendation: keep Strata-SYCL (`momoe/sycl`) as the fast qwen4exp path; for arch coverage, run momoe_metal.cpp on ggml-sycl (Route A) and replace its hottest ggml-sycl ops with machx kernels (grouped K-quant MoE GEMV + Q4_K XMX GEMM) rather than adopting machx wholesale.
