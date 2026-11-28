# Research 2 (council r3, Sonnet quick pass): Intel driver / L0 / oneAPI / XMX levers

Method: 7 web searches plus a read of r2 VERIFIED-PLAN, r2 research-2 and BACKLOG-ENGINE. Nothing run, nothing on the GPUs.
Web results were docs, release notes and issue-tracker snippets. None had Battlemage benchmarks for these items, so every gain below is a hypothesis.
NOT repeated (already planned, tried or rejected): persistent compiler cache, in-order queue / discarded events audit, -b/-ub re-sweep, sub-group/GRF spill audit, copy-engine upload queue, L0 command buffer, SYCL graph replay (021), immediate command lists / v2 adapter env matrix (P4), oneDNN XMX FA, DISABLE_DNN A/B, XMX quantised prefill, fixed clocks, FLAT_DEVICE_HIERARCHY, L0 peer probe, oneCCL, large-GRF tile (#31748).

## 1. oneDNN grouped matmul primitive for MoE prefill (Flash-Next)
- Source: https://uxlfoundation.github.io/oneDNN/page_matmul_grouped_cpp.html ; release notes https://intel.com/content/www/us/en/developer/articles/release-notes/oneapi-deep-neural-network-library-release-notes.html
- Licence: Apache-2.0.
- Gives: oneDNN now has a matmul with "grouped encoding" for MoE: per-expert weights in one [experts,K,N] descriptor, one primitive call for all experts. It could replace our per-expert or hand-rolled MoE prefill GEMM loops (BACKLOG P11/S1.7 device-side scheduler + grouped GEMM). It would use XMX through oneDNN's JIT kernels. Prefill gain is unknown. The docs example is FP8 e4m3 and I found no statement that the GPU path supports Xe2 or GGUF-type quantised weights. Our IQ3_XXS experts would need dequant to bf16/f16 first, which costs bandwidth.
- Port: medium to hard. First check whether our pinned oneDNN has it and whether the GPU engine accepts it (a 1-hour probe with a unit test, no model). Note oneAPI 2026.0 dropped oneDNN from Deep Learning Essentials (see 5). Practical only if the dequant-to-bf16 cost is below the grouping win. Quality risk: bf16 accumulate order changes, so it needs the A/A-floor gate.

## 2. Zero-copy import of the mmap'd model/expert pages as host USM (cold start + RAM expert tier)
- Source: https://github.com/oneapi-src/unified-runtime/issues/2848 (a developer reached zero-copy kernel access with L0 `ZEX_HOST_MEM_ALLOC_FLAG_USE_HOST_PTR`; the SYCL `prepare_for_device_copy` / import path was reported NOT working); L0 spec https://spec.oneapi.io/level-zero/1.10/core/PROG.html (host allocations: same pointer valid on host and devices).
- Licence: MIT / Apache-2.0.
- Gives: it could cut the load-time memcpy for weights that stay in the page cache. It could also let the GPU read cold experts straight from pinned host pages over PCIe instead of a staged upload. The staging step is what S5.1/P17 (pinned-staging expert reads) tries to speed up. Gain is unmeasured: PCIe read from host is slower than VRAM, so it helps only for the cold tail and for load time, not for hot decode.
- Port: hard. It means raw L0 calls (Rust, via b50-link's ring) and the SYCL import path is reported broken. Do a one-day feasibility probe: mmap a file, import or allocate USM host with the flag, run a trivial kernel reading it on each card. No model load needed.

## 3. Xe GuC SLPC power profile (base vs power_saving), read-only check first
- Source: https://lists.freedesktop.org/archives/dri-devel/2025-January/486434.html (i915 patch) ; xe version "drm/xe/guc: Add SLPC power profile interface" (https://mirrors.lzu.edu.cn/git/linux-net/-/commit/4a82ceb04ad4bbb9cc20925abccb70938313e555) ; freq docs https://kernel.org/doc/html/v7.1-rc5/gpu/xe/xe_gt_freq.html
- Licence: GPL-2.0 (kernel docs and source, reference only, we copy no code).
- Gives: SLPC has two profiles. `power_saving` uses conservative frequency ramp thresholds and skips waitboost. If the B50s ever sit in `power_saving`, or bursty decode (many tiny launches with host gaps) makes SLPC under-clock between kernels, there is a tail-latency loss. Our earlier "fixed clocks" idea was rejected, but this check is different: it only reads the profile and compares `act_freq` with `max_freq` during a decode run. Expected gain is 0 if already `base` (the default), and a few % if a host tool had set power_saving.
- Port: trivial and read-only (cat the sysfs files, under tile0/gt0/freq0 and the xe device dir). Any write is a host change and needs the lead's OK. I could not confirm the exact xe sysfs file name from the results.

## 4. XMX (DPAS) kernels via sycl-tla for 3-4 row verify mat-vec (MTP window)
- Source: https://github.com/intel/sycl-tla (releases: v0.6 flash-attention rewrite on Xe atoms; v0.8 FA improvements for BMG BF16 and G31 support).
- Licence: BSD-3-Clause (CUTLASS fork). Header-only C++ templates.
- Gives: the MTP verify path uses 3 to 4 rows, which is too small for the oneDNN GEMM and a poor fit for per-row DMMV. B Plan item S2.3/P15 (wide mat-vec for verify windows) is the planned answer. sycl-tla's decode flash attention (bf16, with KV cache) and small-M GEMM tile configs are a licence-clean reference for how DPAS is fed on Xe2 for small M, so we could copy the tile and atom choices instead of deriving them. Xe2 DPAS shape is 8x16x16 per the gist I found, which is unverified.
- Port: hard. It is a C++ template build dependency on the 2026.1 toolchain and needs a quantised-weight (IQ4_NL/IQ4_XS) dequant-in-register path, which sycl-tla does not give us. Use it as a read-only reference first. Quality risk: summation order changes, so the identity gates do not hold for "bit-identical" claims.

## 5. Lock the toolchain: oneAPI 2026.1 + L0 SDK, with oneDNN pulled separately; keep UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS in the env audit
- Source: https://newreleases.io/project/github/ggml-org/llama.cpp/release/b11243 (llama.cpp CI moved to oneAPI 2026.1 and L0 SDK 1.33.1; 2026.0 removed oneDNN from Deep Learning Essentials) ; https://github.com/ggml-org/llama.cpp/issues/22885 (clean build on DPC++ 2026.0, L0 1.28.2; allocation-limit issue above 4 GB, workaround `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`).
- Licence: MIT (llama.cpp) / Apache-2.0.
- Gives: no direct speed. It is a risk and housekeeping item: we use oneDNN FA by default, so a toolchain bump that silently drops oneDNN falls back to the slower non-XMX path. The relaxed-allocation flag matters for the >4 GB single allocations we make for the 27B KV and expert buffers at 128K. Check that our container's env already has it, otherwise a large buffer can fail or fall back.
- Port: trivial (grep our launch env and build scripts, one line in the build-image check "oneDNN present").

## 6. ESIMD/LSC cache hints for streaming weight reads in the mat-vec kernels
- Source: https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/prefetch.html ; DPC++ ESIMD cache hints https://intel.github.io/llvm-docs/doxygen/namespacesycl_1_1__V1_1_1ext_1_1intel_1_1esimd.html ; llama.cpp issue https://github.com/ggml-org/llama.cpp/issues/21517 (Q8_0 decode on Arc Pro B70 reaches only ~21-24 % of bandwidth vs 53-64 % for Q4_K_M; blamed on kernel implementation).
- Licence: Intel docs (reference), Apache-2.0 for the DPC++ headers, MIT for llama.cpp.
- Gives: decode is bandwidth-bound and each weight is read once, so "streaming" (L1 streaming, L3 cached) loads could avoid L1 pollution. Intel says the default cached hint is expected to be best in most cases, and I found no Xe2 GEMV measurement, so the gain may be zero. The issue 21517 numbers suggest at least that the Q8-like paths have headroom, which supports checking our IQ4_NL/IQ4_XS non-reordered paths (BACKLOG U1/P9) before touching cache hints.
- Port: medium. A one-line hint change in the hottest mat-vec kernel via `sycl::ext::oneapi::experimental` / ESIMD, built behind an env switch and A/B'd with VTune counters. Do it only after the reorder port (U1) lands.

## 7. Check which L0 `ZE_` / `UR_L0_` allocation modes our 128K KV and expert buffers use (device vs shared, 2 MB pages)
- Source: https://spec.oneapi.io/level-zero/1.10/core/PROG.html (memory types) ; https://oneapi-src.github.io/unified-runtime/core/LEVEL_ZERO.html (UR L0 environment variables).
- Licence: MIT / Apache-2.0.
- Gives: if any large buffer is allocated through the shared or relaxed path instead of plain device USM, its pages can migrate and TLB behaviour can differ. Page-fault stalls would show up as long-context decode variance. I found no direct evidence this happens in our build; this is an audit item to rule it out, not a known loss. Expected gain 0 to low single digits at 128K.
- Port: easy (grep `malloc_shared`, `malloc_host`, `sycl::malloc_device` in ggml-sycl, plus a VTune memory-page summary of job 0504 at long context). Any change is behind an env switch.

## Bottom line
Nothing here is a likely double-digit win. Best value per hour: item 5 (risk and housekeeping, trivial), item 3 (read-only check, could explain run-to-run variance), and item 1/2 as short feasibility probes that need no model load. Items 4 and 6 are real kernel work and belong after the reorder port (U1/P9) and the verify mat-vec (S2.3). Items I could not verify from the search results are marked as such; none of the sources gave Battlemage benchmark numbers.
