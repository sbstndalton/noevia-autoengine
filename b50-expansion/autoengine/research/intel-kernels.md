# Intel XPU kernel sources for a standalone C++ SYCL engine (Xe2 / BMG)

Researched 2026-11-12 from shallow clones in `~/noevia-work/autoengine/vendor/` (nothing built or run).
Paths below are relative to `vendor/<repo>/`.

## 1. Repos, HEAD, licence

| Repo | HEAD SHA | Commit date | Licence |
|---|---|---|---|
| llm-scaler | 01fbfd742bc165d2a98074b7dd77d5c296d93bbe | 2026-11-12 | Apache-2.0 (root LICENSE; 85 files SPDX Apache-2.0, 2 MIT in omni/.../kitchen_*.cpp). No separate licence in `vllm/custom-esimd-kernels-vllm/`, so it inherits the root Apache-2.0 |
| vllm-xpu-kernels | 1f31a8ecd501c5b37b081dc76ebcf5b2c905e77b | 2026-11-11 | Apache-2.0 (176 files); BSD-3-Clause on 16 files, incl. the CUTLASS-derived attn `chunk_prefill_mainloop.hpp`, `chunk_prefill_kernel.hpp`, `paged_decode_kernel.hpp` and `grouped_gemm_xe2_interface.hpp` |
| sycl-tla | 7b56b936b87f799f80dde60c2fd8d11c1128cebb (v0.9.3 line) | 2026-09-23 | BSD-3-Clause (NVIDIA + Intel); a few `include/cute/util/compat/*` files are Apache-2.0 |
| omni-xpu-kernel (JWLHS) | cb694edad353e05245c50552abfdd935f4b23d77 | 2026-08-16 | NO LICENSE file in repo. `pyproject.toml` metadata says Apache-2.0, but that is not a grant. READ ONLY, never copy. (The upstream it forks, llm-scaler/omni/omni_xpu_kernel, is Apache-2.0 and is the legitimate source of the same ideas.) |
| ipex-llm | de6bce27133ab250f13fd5d549c197519ce16d30 | 2026-01-28 | Apache-2.0 (sparse checkout, docs only) |

## 2. llm-scaler: custom ESIMD kernels (the most directly relevant find)

Location: `vllm/custom-esimd-kernels-vllm/` (about 15.6k lines). Plain ESIMD (`sycl::ext::intel::esimd`, `esimd::xmx::dpas`, LSC 2D loads via `experimental/esimd/memory.hpp`), not CUTLASS.
Build: `-fsycl -fsycl-targets=spir64_gen -Xs "-device ..."`, with optional `-options -doubleGRF` (`esimd_build_extention.py:286-325, 839`). Torch coupling is thin: the kernel bodies are `.h` / `.sycl` files and the torch glue is in `csrc/xpu/torch_extension*.cc`.
- Dense GEMV/GEMM headers `csrc/xpu/esimd_kernels/`: `fp16_GEMV.h`, `int4_GEMV.h`, `int4_GEMM.h` (DPAS, group size 128, uint8 [N,K/2] packed int4 + fp16 scales), `fp8_GEMV_bmg.h`, `fp8_GEMM_pert.h`, `fp8_GEMM_blockscale.h`, fused norm+GEMV (`norm_gemv_int4.h`, `resadd_norm_gemv_int4.h`).
- Q4_0 on-GPU quantiser `csrc/xpu/q4_0_quant.sycl` (ggml-style Q4_0 packed into int32 nibbles, fp16 scale per 128; NOT the 18-byte ggml block layout).
- MoE:
  - `csrc/moe_batch/moe_int4.sycl` (4001 lines) and `moe.sycl` (2648).
  - `moe_batch/moe_decode_gemv.h`: M==1 expert GEMV, FP8. Header claims MoE decode was capped at about 316 GB/s by 16B-wide 2D loads, dense GEMV about 574 GB/s, and the fix is 1D block_load (64B cacheline on BMG).
  - `moe_batch/int4_nmajor_gemm.h`: DPAS int4 grouped GEMM, weight [E,N,K/8] int32, fp16 scales, fp16 acts.
  - `moe_prefill/moe_prefill_int4.sycl`: K-major int4 prefill grouped GEMM.
  - `moe_batch/moe_fp8_grouped.h`: its comment notes the FP8 up-GEMM reaches only about 5 TFLOPS (dequant/shuffle bound).
- Attention: `csrc/eagle/page.attn.h` and `page.attn.fp8.h` (about 1.0k and 1.2k lines): paged SDPA decode, GQA-4 two-phase, with a split-KV poll-based reduction, fp16/bf16 and fp8 KV. No prefill flash kernel in this dir.
- Types: fp16/bf16 acts; int4 (sym, group 128), fp8 e4m3 (per-tensor and block-scale), fp8 KV. No GGUF k-quants.
- Interface: torch ops (`torch::extension`, `c10::xpu::XPUStream`). Kernel headers are reusable standalone with a small shim (replace the tensor pointers and queue).
- Efficiency claims: only the code comments above. No B60 or B580 table in the README, only `reference_perf_b60.csv` listed in a doc dir. Treat everything as unverified.
- Caveat: tuned for B60/B70 (BMG-G21) and vLLM tensor layouts; the int4 layout is Intel-specific ("implement_zp two's complement nibbles"), so GGUF weights need a repack.

## 3. vllm-xpu-kernels (`csrc/xpu/`)

Targets `intel_gpu_pvc;intel_gpu_bmg_g21;intel_gpu_bmg_g31` (+ Xe3p/CRI). Needs oneAPI 2026.1 DPC++, PyTorch 2.15+xpu, CMake >= 3.26. Fetches sycl-tla via FetchContent (`CMakeLists.txt:329-400`).
- Grouped GEMM (MoE): `grouped_gemm/xe_2/{grouped_gemm_xe2.hpp, gemm_xe2.hpp, gemm_xe2_policy.hpp, grouped_gemm_xe2_interface.hpp}` (about 1.5k lines). CUTLASS/CuTe (sycl-tla) route with XMX DPAS.
  - B types: bf16/fp16, int4_t (group 32/64/128/256 scales), MXFP4 (e2m1), fp8 e4m3/e5m2 (per-tensor, MXFP8, block FP8), selected through the `LayoutKind` enum (`gemm_xe2.hpp:~60`).
  - A is bf16/fp16 only (w4a16 style). Fused shared-expert decode: `moe_shared_fused_decode_xe2.cpp`.
  - Interface: `cutlass_grouped_gemm_interface(torch::Tensor ...)`. The inner `MoEGEMM<...>` is a CUTE_DEVICE templated function taking raw pointers, so it can be launched from plain SYCL without torch once the CUTLASS headers are on the include path.
- Attention Xe2: `attn/xe_2/{kernel/chunk_prefill_kernel.hpp (542), kernel/paged_decode_kernel.hpp (882), collective/chunk_prefill_mainloop.hpp (1459), chunk_prefill_epilogue.hpp, chunk_prefill_scheduler.hpp}`. This is a CUTLASS flash-attention v2 style kernel; the paged decode kernel is split-KV style. fp16/bf16 and fp8 e4m3/e5m2 KV with scales.
  - Template-instantiated per (head dim, block size, policy) from `.cpp.in` templates plus `kernel_configs/*.conf` (`KERNEL_CONFIGURATION.md`); a full build takes about 60 min. Torch is only in `fmha_xe2.cpp` / `paged_decode_xe2.cpp` / `attn_interface.cpp`.
- oneDNN wrappers `onednn/{int4_gemm_w4a16.h, fp8_gemm_w8a16.h, fp8_gemm_w8a8.h, fp4_gemm_w4a16...}`: oneDNN matmul with u4/s8 weights, `fpmath_mode f16/bf16`, per-group scales and zero points. This is a clean model for a non-torch call (see section 6).
- Not present: GGUF k-quants, a MoE int4 GEMV for decode (decode goes through the grouped GEMM or the fused decode op), a standalone C++ API.
- Reuse difficulty from a standalone engine: medium-high. Needs sycl-tla headers (header-only) plus a hand-written launcher in place of the torch glue. Compile times and template bloat are large.
- Claimed efficiency numbers: none in README/docs. Benchmarks are in `benchmark/` (not run).

## 4. sycl-tla (`examples/`, `include/cute`, `include/cutlass`)

- Header-only library at use (CUTLASS-style; CMake only builds examples/tests). Compile with `icpx -fsycl` and `-DCUTLASS_ENABLE_SYCL=ON -DDPCPP_SYCL_TARGET=intel_gpu_bmg_g21` (or `_g31`, `_pvc`, `_cri`). Requires oneAPI DPC++ 2025.1+ (matrix says 2025.3+ for Xe2, G++13, compute-runtime 26.01, IGC 2.27). The Dockerised image has 2026.1, which is fine.
- BMG GEMM templates: `examples/00_bmg_gemm`, `01_..._collective_builder`, `03_streamk`, `05_..._epilogues`, `08_bmg_gemm_f8`, `13_bmg_gemm_bias`. MMA atom `XE_8x16x16_F32F16F16F32_TT` (XMX DPAS, 8x16x16). Collectives in `include/cutlass/gemm/collective/xe_mma*.hpp`.
- Mixed precision: `examples/02_bmg_gemm_mixed_dtype/` has `f16_u4_f16`, `f16_u4_s8`, `bf16_s8_bf16`, `f16_s8_f16_tensorwise`. GemmModes: ConvertOnly, ConvertAndScale, ConvertAndScaleWithZeroPoint (header comment of `02_bmg_gemm_f16_u4_f16.cpp`). Implementation `xe_mma_mixed_input.hpp`; 4/8-bit to bf16/half register reorders live in `cute/arch` (`XE_REORDER_{U4,S4,S8,U8,E2M1,E4M3}_{HALF,BF16}_SEQ`). Limits: group size must be a multiple of the k-block, scales/zeros must be MN-major, and IGC bug workaround `export IGC_allowDecompose2DBlockFuncs=0` is needed.
- Grouped/MoE: `04_bmg_grouped_gemm`, `09_..._f8`, `10_..._mixed_dtype`, `12_xe20_moe_gemm_cute_interface/{moe_gemms.hpp, moe_grouped_gemm.hpp, moe_tile_scheduler.hpp}` (Xe2 MoE with a CuTe interface). `06_bmg_flash_attention` gives FMHA. `50/51_xe35_*` are Xe3p block-scaled.
- No GGUF k-quant types; Q4_0 (block 32, fp16 scale) is expressible as u4 plus group-32 scales plus a -8 zero point, but Q4_K/Q6_K superblocks are not.

## 5. omni-xpu-kernel (ideas only, no copying)

Fork of llm-scaler `omni/omni_xpu_kernel` with A770/DG2 changes. Contents: ESIMD SDP attention (`lgrf_uni/`, `csrc/sdp*.`, DG2 D64/D128 DPAS flash), CUTLASS-SYCL FMHA wrapper (`cute/cute_fmha_torch.cpp`, BMG D128/D64 variants), oneDNN FP8/INT8/INT4 GEMM (`csrc/onednn_*.cpp`), and an ESIMD GGUF dequantiser (`csrc/gguf_dequant.cpp`: Q4_0, Q4_1, Q8_0, Q4_K, Q6_K). It also has SVDQuant W4A4, fused RMSNorm/RoPE/AdaLN, and INT8 ConvRot (Hadamard) quant.
Ideas worth noting: dequant-to-fp16 then oneDNN/XMX GEMM for GGUF prefill; 1D block loads on BMG for the 64B cacheline; interleaved-median benchmarking. Everything here is image/video oriented (not LLM decode). The legitimate Apache-2.0 equivalent is llm-scaler/omni/omni_xpu_kernel (same code, upstream), which should be cited instead.

## 6. ipex-llm (llama.cpp / ollama portable builds)

- ARCHIVED: README top says "THIS PROJECT IS ARCHIVED", with no Intel support, no patches, and known security issues. Last commit 2026-01-28 (README edit). Last feature news is 2025/05.
- Ships only the docs for a llama.cpp portable zip/tgz (`docs/mddocs/Quickstart/llamacpp_portable_zip_gpu_quickstart.md`, Windows and Linux, lists "Intel Arc B-Series GPU") and an Ollama portable zip; binaries are in GitHub Releases (`v2.3.0-nightly`, 2.2.0 signed), not in the repo. The binaries are an old llama.cpp fork (2025-era, ggml-sycl). The docs include `bmg_quickstart.md` for B580.
- No speedup numbers vs upstream SYCL in the repo docs I read; I could not verify any claim. Not reachable for the release page (not fetched). Verdict: do not depend on it. Upstream llama.cpp SYCL has since moved on; ipex-llm is useful only as a historical reference (FlashMoE, low-bit sym_int4 ideas).

## 7. oneDNN / oneMKL in the oneAPI image dfd8e9bfdc67

`docker image inspect` env + `ls /opt/intel/oneapi` (read-only): oneAPI 2026.1 stack. Compiler 2026.1 (icpx/DPC++), oneDNN 2026.0 (`/opt/intel/oneapi/dnnl/2026.0`, GPU-enabled SYCL runtime lib), MKL 2026.1, plus ccl 2022.1, dpl 2022.13, tbb, ipp, vtune 2026.4, umf, tcm. Image env also sets `LLAMA_ARG_HOST/PORT`, so it is a llama.cpp SYCL image.
- oneDNN matmul on SYCL GPU does XMX GEMM for f16/bf16, s8/u8 and weight-only u4/s4/s8/f8 with `fpmath_mode` and scales/zero-points (usage example: `vllm-xpu-kernels/csrc/xpu/onednn/int4_gemm_w4a16.h`, `fp8_gemm_w8a16.h`). It takes a `dnnl::sycl_interop` engine/stream from an existing queue, so no torch is required. It is the fastest route to good prefill GEMM with arbitrary group size; it cannot read GGUF k-quant blocks directly, so a repack/dequant step is needed.
- oneMKL SYCL BLAS (`oneapi::mkl::blas::column_major::gemm`) does fp16/bf16 dense GEMM on XMX, with no weight-only quantisation. Useful only as an fp16 fallback or when dequantising a weight tile first.
- sycl-tla and the vllm kernels are header sources (not in the image); they need a separate clone at build time.

## 8. Recommendation table

| Kernel need | Best source | Licence | Reuse effort |
|---|---|---|---|
| Prefill GEMM on GGUF quants | Dequant GGUF block to fp16 tile (own ESIMD or SYCL kernel; ideas from omni `gguf_dequant.cpp` upstream copy) then oneDNN matmul / sycl-tla `02_bmg_gemm_mixed_dtype` (Q4_0/Q8_0 map to u4/s8 + group-32 scale). Q4_K/Q6_K need a repack to int4 + group scales at load time | oneDNN: Apache-2.0; sycl-tla: BSD-3 | Medium. Q4_0/Q8_0 low-medium; k-quants need a repack or custom dequant (own code) |
| MoE grouped GEMM prefill | vllm-xpu-kernels `grouped_gemm/xe_2/` (int4/fp8/mxfp4, bf16/fp16 acts); alternative sycl-tla `12_xe20_moe_gemm_cute_interface`; llm-scaler `moe_prefill_int4.sycl` / `int4_nmajor_gemm.h` as the ESIMD alternative | Apache-2.0 (+BSD-3 files) / BSD-3 / Apache-2.0 | Medium-high: the pointer-level `MoEGEMM` is clean, but you must write the launcher, link CUTLASS headers, and repack GGUF weights to int4 + scales |
| MoE decode GEMV | llm-scaler `moe_batch/moe_decode_gemv.h` (FP8, M==1) and `int4_GEMV.h` (dense) for the int4 pattern; write own GGUF-native GEMV using the 1D block_load recipe | Apache-2.0 | Low-medium: header-only ESIMD, no torch inside the kernel body; need int4 (Q4_0-like) variant adapted to GGUF layout |
| Attention prefill | vllm-xpu-kernels `attn/xe_2/` chunk_prefill (CUTLASS FA2, fp16/bf16, fp8 KV) or sycl-tla `06_bmg_flash_attention` | Apache-2.0/BSD-3 / BSD-3 | Medium: template/config explosion (per head dim); sycl-tla example is the simplest starting point |
| Attention decode, long ctx | vllm-xpu-kernels `attn/xe_2/paged_decode` (split-KV) or llm-scaler `eagle/page.attn.h` (ESIMD paged GQA decode, fp8 KV) | Apache-2.0 / BSD-3 | Medium; both assume vLLM paged KV layout, so adapt block table or write a contiguous-KV variant |

Notes: (a) no listed source supports GGUF k-quants natively, so a load-time repack or own kernels will be needed whichever source is used. (b) There are no trustworthy B60/B580 throughput numbers in any of these repos; benchmark on our own card. (c) Pin sycl-tla and oneAPI to 2026.1 as in the image; set `IGC_allowDecompose2DBlockFuncs=0` for the mixed-dtype examples. (d) The omni-xpu-kernel fork has no licence; use only the Apache-2.0 llm-scaler/omni upstream for any copying.
