# Research 2 (council r4, Sonnet quick pass): Intel driver / L0 / oneAPI / XMX levers

Method: 9 web searches (this pass and a first one) plus reading r3 research-2, VERIFIED-PLAN headings, BACKLOG-ENGINE, DRIVER-RESEARCH and ITERATIONS greps. Nothing run, no GPU.
Honest summary: the driver-level levers are mostly exhausted. Immediate command lists/v2 adapter (P4), SYCL graph (021, no gain), oneDNN FA, DISABLE_DNN, copy-engine queue, fixed clocks, FLAT_DEVICE_HIERARCHY, peer probe and the toolchain lock (we already ship DPC++ 2026.1.1, compute-runtime 26.18 in image) were already tried, rejected or planned, and are NOT repeated. Web results were release-note summaries and mirrors with no Battlemage measurements for most items, so every gain is a hypothesis. Items 1-3 are new vs r3.

## 1. Sub-group size 16 for DPCT-migrated K-quant DMMV kernels (check our fork)
- Source: https://github.com/ggml-org/llama.cpp/pull/21700 (follow-up commit 788fcbc5 swaps a hardcoded 16 for WARP_SIZE).
- Licence: MIT.
- Gives: the PR reports kernels migrated from CUDA kept a 32-wide sub-group although Intel native is 16; author claims 2.3-2.7x prefill on Arc Pro B70 for K-quant DMMV, token generation neutral. Our prefill uses dequant+GEMM or the ESIMD combo for most types, so the gain only applies where a K-quant weight still goes through DMMV (BF16/Q8/K-quant tensors in the 27B and Flash-Next, attention/shared-expert parts). Single-user benchmark, unverified.
- Port: easy to check (grep `WARP_SIZE`/`QK_WARP_SIZE`/`reqd_sub_group_size(32)` in our dmmv.cpp; if the fork still has 32, it is a few-line cherry-pick). Needs an op test plus one prefill A/B; quality-neutral (same maths, reduction tree width changes, so check with the A/A floor). Overlaps the "sub-group/GRF spill audit" only partly: that audit is about spills, not about 32 vs 16 width.

## 2. Compute-runtime 26.40 multi-queue / ring-buffer / front-end-copy changes: image bump with a cheap A/B
- Source: https://phoronix.com/news/Intel-Compute-26.40.40196.8 ; notes https://github.com/intel/compute-runtime/releases ; https://dgpu-docs.intel.com/releases/rolling-release-notes.html
- Licence: MIT (runtime), reporting only.
- Gives: Phoronix lists "improved multi-queue usage", a larger usable local-memory ring buffer, a front-end copy capability and an experimental event-flags extension. These are mostly framed for the new GPU D / Crescent Island parts, not stated as Battlemage. Possible relevance: our two-card exchange and copy-queue paths. DRIVER-RESEARCH row 8 already plans the image rebuild on 26.40 (to see if the cmdlist_hw.inl copy abort is fixed); this finding adds: run the existing exchange micro-benchmark and prefill A/B on that image so any free speed-up is captured, not just the abort fix. Expected gain: unknown, likely 0-3 %.
- Port: trivial (userspace image rebuild, already planned). Risk: runtime change can shift numerics only via JIT, so re-run the op tests.

## 3. oneAPI 2026.1 vs 2025.3 gain on Arc (verify we are not leaving a build-flag gain)
- Source: llama.cpp commit/CI note reporting an Arc B570 prompt-processing jump from 434 to 1331 t/s on 2026.1 (found via https://newreleases.io/project/github/ggml-org/llama.cpp/release/b11243 ; the number itself is a single user report, not verified). Compiler notes: https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-dpcpp/2026.html
- Licence: n/a (toolchain; compiler is free to use, release notes only).
- Gives: we already ship 2026.1.1, so this is likely already banked. The residual action is a read-only audit: confirm our build used the same flags llama.cpp CI uses on 2026.1 (AOT target for bmg-g21, `-fsycl-targets=intel_gpu_bmg_g21`, no JIT fallback at runtime) because a JIT-vs-AOT mismatch silently costs cold start and sometimes speed. Ties to the persistent compiler cache item already planned.
- Port: trivial (config read). No new GPU job beyond one cold-start timing.

## 4. Level Zero cache-reservation / cache-advice extension for the shared KV or exchange buffers
- Source: https://oneapi-src.github.io/level-zero-spec/level-zero/1.4.8/core/EXT_CacheReservation.html (zeDeviceReserveCacheExt, zeDeviceSetCacheAdviceExt)
- Licence: MIT (spec/headers).
- Gives: lets a process reserve part of the last-level cache for a region so hot small buffers (exchange ring, recurrent state, KV tail) stay resident across the weight streaming. Only plausible gain is on the card-to-card exchange (30 % of 27B prefill) and the 27B attention at 128K (38 % of decode). No source I found confirms the extension works on Xe2/Battlemage, and the release notes talk about L3, not the L2 the B50 exposes. High chance it is a no-op or unsupported.
- Port: medium: a Rust call in b50-link plus SYCL-side pointer interop; start with a 30-minute probe that only checks the return code on the B50 (no model). Treat as speculative; drop quickly if it returns UNSUPPORTED.

## 5. Host-side: SLPC power profile read-only check (carried from r3 item 3, not yet in plan)
- Source: https://kernel.org/doc/html/latest/gpu/xe/xe_gt_freq.html ; patch https://lists.freedesktop.org/archives/dri-devel/2025-January/486434.html
- Licence: GPL-2.0 (docs/reference only, no code copied).
- Gives: if the B50 sits in `power_saving`, bursty decode may under-clock between kernels. It is a one-line read of sysfs; any change is a host change needing lead approval. Expected gain unknown, plausible small but free for tail latency.
- Port: trivial, read-only (cat the freq/power-profile files while idle and under a short existing job; no new job).

## 6. XMX multi-column int8 mat-vec (#29864) is already in our base: check which types it covers
- Source: https://newreleases.io/project/github/ggml-org/llama.cpp/release/b11821 (multi-column mul_mat_vec_q for reordered K-quant and Q8_0, int8 DPAS via ESIMD, 2-80 columns, fused gate/up GLU up to 16 columns; env GGML_SYCL_XMX_MAX_COLS default 80, GGML_SYCL_XMX_GLU_MAX_COLS default 16).
- Licence: MIT.
- Gives: it is the upstream version of what we are building by hand (IQ4 has no multi-column path, the fused IQ4_XS gate/up gave only +1.9 %). Action: confirm the two env vars are not set to 0 or overridden by our rules, and list which tensor types in each model hit this path versus fall back (IQ4_NL, IQ3_XXS, Q2_0 do not, per the plan). Extending the same ESIMD DPAS template to IQ4_NL/IQ3_XXS dequant is the clean route for the 3-4 row MTP verify window (backlog P15/S2.3), and it is the licence-clean reference the r3 sycl-tla item was looking for, already merged in our tree.
- Port: audit is trivial (env/log check); extension to new types is medium-hard (new dequant-in-register for IQ types, needs op tests and the A/A floor).

## Not worth chasing (checked)
- oneDNN FA via XMX (#25222: x1.21 at p=512, x4.26 at p=80k on Qwen3.6-27B Q8_0 prefill per the release note): already in the "not repeated" list (BACKLOG/oneDNN FA). The only new data point is the large long-context number; if the earlier verdict was made on short context, re-read it against 80K, since our 128K prefill is where this ratio would show. Source https://newreleases.io/project/github/ggml-org/llama.cpp/release/b11463 (check release id). Apache/MIT, easy to flag-test (env), but note the earlier finding that oneDNN breaks run-to-run determinism on Flash-Next.
- Zero-copy host USM import (r3 item 2), grouped oneDNN matmul (r3 item 1): unchanged from r3, no new evidence.
- SYCL graph replay, immediate cmdlists, v2 adapter: closed by measurement.

## Bottom line
Cheapest real chances: (1) the sub-group-16 DMMV check, (2) piggyback an A/B on the already planned 26.40 image bump, (6) audit which types miss the upstream XMX multi-column path. The L0 cache extension is a 30-minute probe at best. No finding here is a likely double-digit win.
