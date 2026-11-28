# Research 2 (council r5, Sonnet quick pass): Intel driver / L0 / oneAPI / XMX levers

Method: 5 web searches this round plus the r4 research-2 file, r4 VERIFIED-PLAN rejected list, BACKLOG-ENGINE and ITERATIONS greps. Nothing run, no GPU, no edits outside council/r5.
Honest summary: driver-level levers are close to exhausted. Already tried/rejected/planned and NOT repeated: immediate cmdlists / v2 adapter, SYCL graph, oneDNN FA, DISABLE_DNN (note: oneDNN is also the Flash-Next nondeterminism source, being tested), copy-engine queue, L0 cache reservation, multi-column XMX mat-vec (#29864), sub-group-16 DMMV, 26.40 runtime bump, SLPC power profile. The items below are new vs r1-r4 (grep of ITERATIONS/BACKLOG/VERIFIED-PLAN found no row for GRF mode, ESIMD cache hints, USM-system, or the xe ULLS kernel work). Web sources are docs and news with no Battlemage measurements, so every gain is a hypothesis; none is a likely double-digit win.

## 1. Per-kernel large-GRF / register-allocation mode for the ESIMD/SYCL hot kernels
- Source: https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/current/small-register-mode-vs-large-register-mode.html (flag `-ftarget-register-alloc-mode=<dev>:{small,large,auto}`, kernel property `use_large_grf` in sycl/ext/intel/experimental).
- Licence: documentation / compiler feature; no code to copy (Apache-2.0 LLVM headers for the property).
- Gives: Intel documents large GRF as helping kernels with heavy unrolling and register pressure (our MMVQ/ESIMD DPAS verify kernels, GDN state kernels). Docs are written for PVC; I found nothing saying Xe2/BMG has a selectable large mode, and defaults on non-PVC are small. Real chance is "not supported on bmg-g21, silently ignored". Expected gain: 0 to a few % on prefill kernels that spill; related only partly to the existing GRF-spill audit (that audit reads spills, this changes the mode).
- Port: easy probe. Compile one kernel with the flag/property, check the IGC spill report (`-Xs "-options -ze-opt-large-register-file"`-style) and one op test plus A/B. If the compiler rejects or the binary is identical, drop in 30 min. Needs the A/A floor; maths unchanged.

## 2. ESIMD load cache hints for streamed expert/weight blocks (L1 streaming / const_cached)
- Source: https://intel.github.io/llvm-docs/doxygen/namespacesycl_1_1__V1_1_1ext_1_1intel_1_1esimd.html (cache_hint enum: uncached, cached, streaming, const_cached; L1/L3 hint properties on block_load / prefetch) and https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/current/prefetch.html (best default is L1C+L3C).
- Licence: Apache-2.0 (LLVM/DPC++ headers); docs.
- Gives: decode is weight-bandwidth bound; weights are read once per token, so polluting L1/L2 with them evicts the KV tail, recurrent state and activations (27B attention is 38 % of decode at 128K). A `streaming` hint on weight block loads in our ESIMD kernels might keep the hot small buffers resident. Evidence is weak: Intel says the default hints are usually best, and one third-party note reports uncached STORES as much slower. Plausible gain at 128K only, 0-3 %.
- Port: easy to medium. A one-line properties change on the weight `block_load` in the ESIMD mat-vec, templated behind an env/compile switch, then op tests + a 128K decode A/B. Also check alignment (1/2-byte alignment makes the compiler emit gather instead of block-load: Intel LLVM commit note) so verify our weight loads state 16-byte alignment; that part is a free audit.

## 3. Linux 7.4 xe driver: CPU binds + ULLS on the migration queue (host kernel, we run 7.0.0)
- Source: https://phoronix.com/news/Intel-CPU-Binds-ULLS-Migration (series "CPU binds and ULLS on migration queue", intel-xe list Aug 2025); related THP for device pages in 7.1: https://www.phoronix.com/news/Intel-Xe-Purgeable-BO and https://lwn.net/Articles/1053533/.
- Licence: GPL-2.0 kernel, reference only, nothing copied.
- Gives: Intel measures BMG copy jobs 30-40 us faster per migration job than GuC submission, more on a cold GPU. Applies to kernel-driver migration copies (page faults / SVM / eviction), NOT to our SYCL queue copies, so decode speed gain is probably nil unless the engine relies on USM-shared or evicting memory. Possible relevance: cold start / first-token after idle, and any swap of expert pages. Costs more power (idle ULLS batch).
- Port: not for us to port. It is a host kernel change (7.4 due about late December 2026): note for the manager; test only when MS02 gets the kernel, with the existing cold-start job. Low priority, honest "probably nothing".

## 4. GGML_SYCL_USM_SYSTEM (system-allocator USM for >=1 GB buffers) as a cold-start / memory lever
- Source: llama.cpp release note b9673 https://newreleases.io/project/github/ggml-org/llama.cpp/release/b9673 (optional path allocating GPU buffers of >=1 GB through USM system allocations; off by default, build option GGML_SYCL_USM_SYSTEM); UR env reference https://oneapi-src.github.io/unified-runtime/core/LEVEL_ZERO.html.
- Licence: MIT (llama.cpp); UR docs Apache-2.0/MIT.
- Gives: system-USM lets the GPU address host pages directly, which could allow mmap'd weights to be used in place (no copy in load), i.e. the "cold load 16.8 s" and the host-RAM duplicate during load. Risks: GPU access to host pages is PCIe-speed, so only for cold/rarely used tensors (CPU-resident experts), never hot weights; needs SVM/IOMMU support on the B50 stack. r3 item "zero-copy host USM import" was judged no new evidence; this adds a concrete upstream build option to read before re-deciding.
- Port: medium. Read the upstream diff (does it exist in our fork?), check `zeMemGetAllocProperties` support with a no-model probe, then one cold-start A/B. Drop if the device reports no system-USM capability (`sycl::usm_capabilities` / `aspect::usm_system_allocations`, a 10-line probe).

## 4b. UR_L0_DISABLE_USM_ALLOCATOR (pool off) probe for the exchange/staging buffers
- Source: https://oneapi-src.github.io/unified-runtime/core/LEVEL_ZERO.html (default 0 = pooling on).
- Licence: docs, MIT/Apache.
- Gives: the UR USM pool suballocates small buffers; for pinned exchange/staging buffers of fixed size, pooling may add one extra suballocation hop and hide residency behaviour. No published number; expected effect near zero, but it is an env-only A/B (one job cell) and the UR_L0 knobs list shows it was not in the r4 immediate-cmdlist/v2 rows.
- Port: trivial (env var in a flags-only cell); can ride in an existing flag-sweep worker. Likely no change; listed for completeness.

## 5. Check ULLS-style "relaxed allocation limits" and per-buffer size ceiling in llama.cpp issue #22885 (memory side)
- Source: https://github.com/ggml-org/llama.cpp/issues/22885 (dual Intel GPU, one 25.4 GB tensor alloc failed with L0 v2 off and `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS` on).
- Licence: issue text, reference.
- Gives: not a speed lever; a memory-planning warning: single allocations above 4 GiB / device-specific max can fail, and our layout cells (-ts 42,7, 128K KV) may be limited by max single alloc, not total VRAM. A read-only audit of `zeDeviceGetProperties.maxMemAllocSize` on the B50 vs our largest buffer (KV, expert tensor) would tell whether chunking KV would unlock longer context or a better split.
- Port: trivial (query, no model). Value is only if some config currently fails or is split to dodge it; otherwise drop.

## 6. Explicit-sync / L0 event-flag extension on the exchange path (follow-on of r4 item 2)
- Source: https://github.com/intel/compute-runtime/releases and https://dgpu-docs.intel.com/releases/rolling-release-notes.html (experimental event flags / multi-queue items in 26.40, already planned as an image bump).
- Licence: MIT.
- Gives: nothing new beyond r4 item 2; only the specific suggestion to measure host-visible vs device-scope event signalling on the card-to-card exchange (30 % of 27B prefill) once the image is bumped. Already "B50LINK=2 gave only +1 %", so expect a small number.
- Port: trivial once the 26.40 image exists; no separate job.

## Not worth chasing / checked this pass
- PCIe P2P/dma-buf between the two B50s: searches found no source confirming it works on Battlemage; the existing exchange work covers the host-bounce path (reported +1 % after the reorder, 34 % faster exchange alone).
- Vulkan backend for hybrid models: third-party reports say Vulkan is better on hybrid/long context for some cards; our SYCL fork is far ahead on our own kernels, no reason to switch.
- Stores with uncached/streaming hints: reported slower; do not use on KV writes.

## Bottom line
Cheapest real chances: (1) large-GRF probe (30 min, likely "unsupported"), (2) ESIMD streaming hint plus the 16-byte-alignment audit of weight block loads, (4) the system-USM capability probe for cold start. Items 3, 5, 6 are reference/host-side. None is likely above the +15 % bar; the honest expectation is the driver/runtime side of the engine is near its ceiling and remaining wins are in our own kernels and layout.
