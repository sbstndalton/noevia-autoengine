# Research 2: Intel driver / L0 / oneAPI / XMX levers (council r1, Sonnet, quick pass)

Method: 6 web searches plus a grep of ITERATIONS.md and BACKLOG-ENGINE.md. Several results were secondary sources
(blogs, mirrors); those are marked UNVERIFIED. Nothing was run (read-only task). The r0 VERIFIED-PLAN.md does not exist.
Already tried or rejected, so NOT proposed: SYCL graph replay (021, no effect), IQ4_NL multi-column MMVQ (done),
add+rms_norm+mul fusion (already in tree), two-SSD striping, io_uring (+2.4 %).

## 1. L0/UR runtime env sweep on the 27B allreduce host waits (BACKLOG P4, never measured)
- Source: https://oneapi-src.github.io/unified-runtime/core/LEVEL_ZERO.html (UR_L0_USE_IMMEDIATE_COMMANDLISTS 0/1/2, UR_L0_BATCH_SIZE, UR_L0_REUSE_DISCARDED_EVENTS, event-pool/caching vars); https://www.intel.com/content/www/us/en/developer/articles/guide/level-zero-immediate-command-lists.html (since oneAPI 2025.3, B-series defaults to the L0 V2 adapter, which supports immediate mode only; Intel says tuning is ongoing).
- Licence: docs only (Intel/UR docs; UR code is Apache-2.0 with LLVM exceptions). Env vars cost nothing.
- Gives: lower per-submit and event-wait latency on the ~per-token cross-card exchange. This is the only item that directly targets the 27B round cost that b50-link attacks with code. Size is unknown: no published Arc decode benchmark exists. Cheap to rule out.
- Port: trivial (env only), but needs GPU slots. Matrix: SYCL_UR_USE_LEVEL_ZERO_V2=0/1 x UR_L0_USE_IMMEDIATE_COMMANDLISTS=0/1/2 (only V1 honours it) x UR_L0_REUSE_DISCARDED_EVENTS. Our SYCL_ENABLE_DEFAULT_CONTEXTS=0 is already set. Check the V1/V2 adapter actually in use first (SYCL_UR_TRACE=1). Bit-identical output expected, so no quality risk.

## 2. oneDNN-graph XMX flash attention for prefill / long context
- Source: llama.cpp release b10208 notes "[SYCL] F16 Flash Attention with XMX engine via oneDNN graph API" (https://newreleases.io/project/github/ggml-org/llama.cpp/release/b10208); oneMKL-GEMM FA variant in a neighbouring release (b10016/b11463 notes) and its GLM MLA application.
- Licence: MIT (llama.cpp); oneDNN Apache-2.0; oneMKL ISSL (runtime-redistributable, we already link it for Flash-Next GEMM).
- Gives: the claim is ~4.3x prefill at 80K context on a B70 (single contributor, UNVERIFIED). This could matter for long-context and the 128K Flash-Next case (10.1 t/s @128K). It applies only if our b303 fork lacks it. Not found in our notes; I did not inspect the source tree, so grep ggml-sycl for "dnnl" and "fattn" first.
- Port: medium. It is a cherry-pick of an upstream PR plus a oneDNN build dependency. Caveats from the issue tracker: FA corruption on iGPU Xe2 and a revert of an F16 score-storage change, so run the quality gate (needle @32K/128K, KL). U2 (the shim breaks the oneMKL JIT) means keep the b50-link trace shim off this path.

## 3. Disable/enable oneDNN (GGML_SYCL_DISABLE_DNN) A/B and oneDNN prefill GEMM for non-quantised ops
- Source: community SYCL guide https://chun-tao.notion.site/llama-cpp-on-Windows-with-2x-Intel-Arc-B580-SYCL-346a933dad9d80a6acade7a9937cf8e5 (sets GGML_SYCL_DISABLE_DNN=1); llama.cpp docs/backend/SYCL.md.
- Licence: MIT / Apache-2.0.
- Gives: oneDNN is used for F16/BF16 GEMM and some softmax/conv paths. The Flash-Next bf16 mat-vec costs ~16 ms of ~86 ms/token (ITERATIONS 01:42Z; 1.38 GiB of BF16 read per token). A DNN-on vs DNN-off A/B on the BF16 path is a free check. If oneDNN's XMX bf16 matvec is not engaged (matvec is bandwidth-bound anyway, so expect small gains), converting those weights to a reorder/f16 layout is the real lever.
- Port: trivial A/B (env or build flag), low expected gain.

## 4. XMX (joint_matrix / DPAS) in prefill for quantised weights (dequant-in-register -> XMX)
- Source: https://vllm.ai/blog/2025-11-11-intel-arc-pro-b (vLLM XPU on Arc Pro B-series uses XMX paths and oneDNN int4/fp8 GEMM); https://pytorch.org/blog/pytorch-2-9-flexattention-optimization-practice-on-intel-gpus/ (XMX attention tiling); SYCL joint_matrix extension in intel/llvm docs.
- Licence: Apache-2.0 (vLLM, intel/llvm); PyTorch BSD-3.
- Gives: 27B prefill is 406-488 t/s. Prefill is compute-bound, and a custom IQ4_NL/Q4_K -> bf16 -> DPAS tile kernel (or oneDNN matmul with a weights-decompression attribute) could raise it. The expected gain depends on whether our prefill already goes through oneMKL/oneDNN after dequant (not checked). Level1Techs claims an undocumented Xe2 int8xint4 XMX instruction: UNVERIFIED, do not rely on it.
- Port: hard. A new kernel with weight-layout work. The oneDNN weight-decompression route is medium but needs a version check and has no Q4_K/IQ4_NL support, only generic int4. Do the per-op prefill profile before committing (skeptic-list item).

## 5. USM host/shared allocation for expert streaming and the pinned-staging path (P17)
- Source: https://oneapi-src.github.io/unified-runtime/core/LEVEL_ZERO.html (USM host/device alloc behaviour; copy-engine variables UR_L0_COPY_BATCH_SIZE, UR_L0_DEVICE_SCOPE_EVENTS, whose doc entry is garbled); Level Zero spec https://oneapi-src.github.io/level-zero-spec/ (zeMemAllocHost, copy command queue groups).
- Licence: MIT (Level Zero), Apache-2.0 (UR).
- Gives: Flash-Next cold start and expert reads (page-cache swings decode up to 35 %, P8). Allocate the expert staging buffer with sycl::malloc_host (pinned, in the copy-engine-friendly path), and issue copies on the blitter/copy engine so they overlap compute. The measured warm path needs only ~58 MB/token from the SSD, so the gain is mainly cold start and the post-eviction tail. It overlaps with P8/P17 and b50-ssd's findings, so low priority.
- Port: medium (SYCL queue with the copy-engine property, or direct L0 via the existing b50-link Rust). Needs a check that the 2 GB-per-allocation limit and MemAvailable ceiling (~47 GB) hold with pinned memory (do not use mlock; lead already forbids it).

## 6. Fixed GPU clocks / performance mode for steady decode (stability and measured speed, not just benchmarking)
- Source: https://intel.github.io/xpumanager/smi_user_guide.html (xpu-smi: frequency range, power limit, scheduler mode); https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/15662 (locking clocks for stable perf tests). Also the Linux 7.4 Battlemage ULLS/CPU-binding news item at https://phoronix.com/news/Intel-CPU-Binds-ULLS-Migration (UNVERIFIED relevance: it covers submission-thread migration).
- Licence: MIT (xpumanager) / GPL (kernel, not ported).
- Gives: (a) cleaner A/B noise floor for the whole council (Flash-Next already sits at ±1.8 %); (b) possibly higher sustained decode if the B50 idles down between small kernels (decode is many tiny kernels with host gaps). Pin CPU affinity of the submitter thread (taskset/sched) on the same NUMA node as the card. That helps with the migration problem the Phoronix item describes, but it is a user-space action and needs no new kernel.
- Port: trivial to try: read the freq with xpu-smi (needs SYSMAN access in the container, not to be changed on the live service without approval, GPU side effects). Per the rules do not change production clocks; test only in a queue slot.

## 7. Batch more kernels per submit: UR_L0_BATCH_SIZE and in-order queue event discarding (kernel launch overhead, decode)
- Source: UR Level Zero reference above (UR_L0_BATCH_SIZE dynamic vs fixed; UR_L0_REUSE_DISCARDED_EVENTS); intel/llvm env var list https://intel.github.io/llvm/EnvironmentVariables.html.
- Licence: Apache-2.0 docs.
- Gives: speculation-verify passes are small kernels, and the graph-replay no-gain result (021) suggests submission is not the bottleneck on V2, but this has not been checked on V1. If V1 with batching beats V2 on the per-pass fixed cost, that is a pure env win. Folds into item 1's matrix; listed separately so the sweep also covers batch size (0/dynamic, 4, 16, 64).
- Port: trivial. Same GPU slot as item 1.

## 8. Reject / watch list (so nobody retries them)
- ZE_FLAT_DEVICE_HIERARCHY: already FLAT by default per Intel's guide (https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/exposing-the-device-hierarchy.html). B50 is single-tile, so no gain. Reject.
- Quantised KV cache on SYCL FA: issue #21517/#19276 report segfault/corruption (UNVERIFIED on our fork). Don't enable for quality reasons.
- oneAPI SYCL graph for decode: already measured, no gain (021). Reject.
- Third-party blog numbers (techyon.pages.dev, runaihome.com: ~2x MoE decode from PR #29809; Q8_0 reorder ~3x): unverified, partly overlaps with our reorder work (Q4_0 MoE reorder is already in, 008b); check PR #29809 against our U1/P9 items before taking any credit.

## Honest bottom line
The runtime-env sweep (items 1+7) is the cheapest and the one nobody has measured (BACKLOG P4); expected to be small, but it also tells us whether the V2 adapter is costing us on the 27B exchange. The oneDNN/oneMKL XMX flash attention (item 2) is the only one with a large claimed number and it targets prefill/long context, but needs a source check against our fork first. No finding here is verified by measurement.
