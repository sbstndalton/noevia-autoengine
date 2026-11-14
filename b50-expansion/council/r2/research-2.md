# Research 2 (council r2, Sonnet, quick pass): Intel driver / L0 / oneAPI / XMX levers

Method: 6 web searches + read of r1 VERIFIED-PLAN, r1 research-2, BACKLOG-ENGINE, ITERATIONS (grep), build scripts. Nothing run.
Web results were mostly docs/issue-tracker snippets with no Battlemage benchmarks; every gain below is a hypothesis, not a measured number.
NOT repeated (already tried/rejected/planned in r1): SYCL graph replay (021), L0/UR immediate-cmdlist + BATCH_SIZE sweep (r1 plan item 2),
oneDNN XMX FA (already default prefill), GGML_SYCL_DISABLE_DNN A/B, XMX quantised prefill kernel, fixed clocks, ZE_FLAT_DEVICE_HIERARCHY
(single-stack cards: no-op), large-GRF flash_attn_tile (#31748, PORT-CANDIDATES row 6), L0 peer-access probe (PORT-CANDIDATES row 9), oneCCL.

## 1. Persistent compiler cache for cold start (NEO + oneDNN/oneMKL JIT), kept on a volume
- Source: https://intel.github.io/llvm/EnvironmentVariables.html (SYCL_CACHE_PERSISTENT, SYCL_CACHE_DIR, SYCL_CACHE_MAX_SIZE 8 GB default); https://intel.github.io/llvm/design/KernelProgramCache.html. The compute-runtime's own IGC cache (NEO_CACHE_PERSISTENT / NEO_CACHE_DIR, default ~/.cache/neo_compute_runtime) is from my memory of intel/compute-runtime docs: UNVERIFIED here, check the repo's FAQ.
- Licence: Apache-2.0 (intel/llvm); MIT (compute-runtime).
- Gives: our ggml-sycl kernels are already AOT (`-DGGML_SYCL_DEVICE_ARCH=bmg_g21`, build-vbatch.sh:9), so only the JIT'd parts pay at start: oneMKL GEMM (Flash-Next), oneDNN SDPA/matmul primitives (fattn.cpp:137), and any non-AOT SPIR-V. In a fresh container with an empty cache dir each of those is recompiled on the first request (part of the 7784 ms first-request cost, size unknown). Our scripts set `SYCL_CACHE_PERSISTENT=0` (Strata INTEL_ARC.md:133: the persistent cache crashed on Xe2 during first compile) and containers are rebuilt per run, so nothing persists.
- Port: trivial to test: mount a host dir as NEO_CACHE_DIR (and, only if the Xe2 crash is gone on the 2026.1 toolchain, SYCL_CACHE_DIR), time request 1 on cold vs warm cache. Prefer NEO's cache over the SYCL one (the crash was reported on the SYCL path). Must not touch production containers; run in an evalq slot. Quality risk none (same binaries).

## 2. Audit queue kind and event creation in the ggml-sycl submit path (in-order + discarded events)
- Source: https://spec.oneapi.io/level-zero/1.10/core/EXT_Exp_CounterBasedEventPools.html (counter-based events: in-order lists only, reusable without reset); https://github.com/oneapi-src/unified-runtime/pull/1709 (UR enables them only when the queue is in-order; benchmark benefit "to be confirmed"); https://github.com/intel/llvm/issues/19777 and https://github.com/intel/llvm/pull/20309 (enqueue free functions return a discarded event so no native L0 event is made, in-order queues only).
- Licence: Apache-2.0 / MIT.
- Gives: decode is thousands of tiny launches per token; per-launch cost on the host thread is event creation + pool traffic. If any of our queues (compute queue, tier/upload queues, the second GPU's queue) is created out-of-order, or code keeps `sycl::event`s it never waits on, the runtime cannot use counter-based/discarded events. 021 (graph replay no gain) says submission is not dominant, so expect single-digit % at best on 27B per-round cost; it matters more for Flash-Next where host-side time is hidden less. Evidence needed first: b50-link trace shows host gap per launch.
- Port: easy to audit (grep `sycl::queue` / `in_order` / `ext_oneapi_submit_barrier` in ggml-sycl.cpp); fix is small C++ behind an env switch (C++ scope: lead's OK). Pairs with r1 item 2's L0 env matrix: run it as an extra column.

## 3. Prefill ubatch/batch re-sweep per model on this hardware (-b / -ub), including the oneDNN 32-row threshold
- Source: https://sanmai.github.io/slop/2026/05/08/llama-cpp-batch-size-arc-b60.html (single-user blog, Arc Pro B60 Battlemage: defaults leave ~25-30 % of MoE prefill and ~8 % dense on the table; UNVERIFIED, self-reported); our own tree: oneDNN SDPA needs >= 32 rows (fattn-onednn.cpp:15/102, per r1 plan) and 27B ubatch is 1024 (ALLREDUCE rows1024 = 5.45 ms, 28 % of a 2.49 s ubatch).
- Licence: MIT (llama.cpp options); blog is just evidence.
- Gives: fewer, larger ubatches cut the allreduce count (130 per ubatch) and, for Flash-Next, the per-ubatch expert-upload drain that r1 opus-3 found (re-done per ubatch). A larger ubatch trades VRAM (compute buffers) and may push 27B/FN memory. I did not find an ITERATIONS row sweeping ubatch on the current builds (grep only; lead should confirm).
- Port: trivial (server flags). Quality none. Caveat: bigger compute buffers compete with KV/expert pinning on GPU0; Flash-Next needs the 44 GB MemAvailable pre-check unchanged.

## 4. Explicit sub-group size and spill audit of our hottest AOT kernels
- Source: https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2023-1/registerization-and-avoid-register-spills.html (high register pressure makes the compiler pick sub-group 8 instead of 16 unless `reqd_sub_group_size` is given); https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/intel-xe-gpu-architecture.html (Xe2 sub-group sizes 16/32, regular 128 GRF vs large 256 GRF mode); Mesa note on large GRF halving thread count: https://phoronix.com/news/Intel-Large-GRF-Mode-Mesa-26.3.
- Licence: docs.
- Gives: #31748 (large-GRF tile FA) shows one kernel spilling 10.6 KB/thread. Nobody has checked the others: the 27B decode set (IQ4_NL ncols, Q4_K reorder, fused gate+up, GATED_DELTA_NET) and Flash-Next's MoE GEMV. A quick audit (ocloc/`IGC` spill report on the bmg_g21 binary, or L0 metrics/VTune "register spill" counters; b50-opus-s0 already has VTune) could reveal a kernel silently running sub-group 8 or spilling, which fixes with one attribute and no algorithm change. Unknown gain; bit-identical output (same math).
- Port: audit = no GPU (offline compile report); fix = per-kernel attribute or `sycl::ext::intel::experimental::grf_size<256>` property, C++ behind a rebuild (not an env switch, so needs the lead's OK on scope and a quality gate via test-backend-ops). Medium.

## 5. USM host allocation + copy-engine queue for the expert/KV upload ring (refinement of r1 item 10)
- Source: https://oneapi-src.github.io/unified-runtime/core/LEVEL_ZERO.html (copy-engine variables), https://github.com/intel/llvm/pull/14835 (UR disables copy engines on Flex/Arc in some cases: so confirm B50 is not on that list before assuming a blitter overlap), https://oneapi-src.github.io/unified-runtime/core/EXP-USM-P2P.html (UR exp P2P API, only if the L0 peer probe passes).
- Licence: Apache-2.0 / MIT.
- Gives: r1 plan item 10 already owns "pinned, overlapped expert upload" through the Rust ring. The new part is the precondition: check whether the B50 actually exposes an independent copy engine (`zeDeviceGetCommandQueueGroupProperties`, a group with `ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY_ONLY`) and whether UR's #14835 check turns it off for Arc. If not, overlapping uploads with compute is impossible via SYCL and only direct L0 (our Rust ring) can do it. This decides item 10's design before code is written.
- Port: a no-GPU-load probe (query only; no models) written in the Rust b50-link crate; trivial. 

## 6. Reuse of KV/compute buffers without queue drains: L0 command-buffer (UR exp) vs. our measured graph result
- Source: https://oneapi-src.github.io/unified-runtime/core/EXP-COMMAND-BUFFER.html.
- Licence: Apache-2.0.
- Gives: nothing new for decode (021: graph replay showed no gain, so skip). Listed only to stop the next researcher: UR command buffers are what SYCL graph lowers to, so 021 already covers it. REJECT.

## Bottom line
Only 1 (cold-start cache) and 5 (does a copy engine exist?) are cheap, bit-identical and not covered anywhere in r1; 4 is a real unknown with a no-GPU first step. 2 and 3 are low-risk checks that fold into r1's existing flag sweep and prefill work. No finding was validated by measurement or by reading our ggml-sycl source for the queue/event question (item 2 audit not done).
