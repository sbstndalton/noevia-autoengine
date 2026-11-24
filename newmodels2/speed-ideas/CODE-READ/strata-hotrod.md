# CODE-READ: Strata-HotRod (sangharshadhyeta/Strata-HotRod, MIT, SYCL port in sycl/, engine 0.1.43-sycl)
Read: sycl/include/strata/sycl_doorbell.hpp (whole), sycl/include/strata/copy_queue.hpp + sycl/src/core/copy_queue.cpp (whole),
docs/INTEL.md (B70 Flash-Next sections, A750 section, "Decode round 2"), docs/perf-ideas.md (top ~100 rows), docs/INTEL_ARC.md headings.
NOT read in depth: sycl/src/program/generate.cpp (13k lines; mechanisms taken from its docs and from arcint's port notes), src/core/expert_source.cpp.
Clone: /srv/noevia-models/b50-scratch/code-read/strata-hotrod. Hardware evidence in docs: B70 (xe), A750/A770 (i915/xe), 2x B60 community run.

## H1. Host<->device flag traffic on Intel needs UNCACHED L1+L3 hints (sycl_doorbell.hpp)  <-- the enabling trick for our doorbell
(1) sys_load(): sycl::atomic_fence(acquire, system) + annotated_ptr with read_hint cache_control<uncached, L1, L3>. sys_store(): annotated_ptr write_hint
 uncached L1+L3, then release fence. sys_store_mapped<T>() for the PAYLOAD (activation, ids, weights) with the same write hint. Their measurements in the file:
 a system-scope atomic load of host USM on an Arc Pro B60 is served from GPU cache forever (bounded ping-pong 263 ms per round trip, 168 of 200 waits hit the bound);
 the uncached L1+L3 read hint: 2.4 us per round trip, 0 of 200. A plain or atomic STORE to host USM on xe reaches the host only when the kernel ends (482 ms into a 482 ms
 kernel); the uncached write hint reaches memory at once. i915 (A750) wants plain stores (uncached hint -11 % there).
 Every device spin is bounded: spin_max(queue) = 20,000 reads on xe (B-series), 2,000,000 elsewhere; an unbounded spin made the xe driver reset the GT (wedged until reboot, twice).
 Too low a bound on a CPU-computing run gave token 0 / NaN logits until it was raised (A750, cold pages in first request).
(2) Ours: grep ggml-sycl for cache_control/read_hint/doorbell: nothing. No device-side wait on host memory at all.
(3) Port: copy the two helpers (50 lines) into ggml-sycl (e.g. host-handshake.hpp). They are the missing ingredient for arcint M1 (see arcint.md). Keep the bound as a runtime
 value from the host (kernel arg), 20k reads default, and make the HOST poison/abort if the call did not complete (NaN poison on the device like arcint kernel_miss_wait).
(4) Exact. (5) Evidence that the pattern works on B-series SYCL: 2.4 us round trip; on A750 an end-to-end engine with ~99 % of experts computed on the CPU while the GPU waits per layer
 runs 10-15 tok/s with 76-92 % MTP acceptance (docs/INTEL.md A750 section) - so the handshake is not a research risk, only a sizing risk.
(6) Screen: the 200-round-trip probe described in arcint.md M1(6); sycl/probe/ in HotRod has the reference harness.

## H2. Copy-engine queue (copy_queue.hpp / copy_queue.cpp make_copy_engine_queue)
(1) Level Zero v2 adapter runs EVERY sycl::queue on the compute engine, even a copy-only one; a 2 MB expert copy (~80 us) blocks kernels behind it. The code queries
 zeDeviceGetCommandQueueGroupProperties, picks the group with COPY and NOT COMPUTE flag (ord 1 on B70), creates an IMMEDIATE command list there
 (ZE_COMMAND_QUEUE_FLAG_IN_ORDER, ASYNCHRONOUS), wraps it with sycl::make_queue<ext_oneapi_level_zero>(in-order) so events/barriers across queues still work.
 Only for Battlemage (A750 hung once); STRATA_COPY_ENGINE=0/1 override; SYCL_UR_USE_LEVEL_ZERO_V2=0 skips it (legacy adapter already uses the blitter).
(2) Ours: ggml-sycl.cpp:1117 creates an immediate list ONLY for dev2dev copies, default ordinal (compute). Expert upload goes through our pinned staging (ggml-sycl.cpp:806..) on the compute engine.
(3) Port: ~100 lines; route expert uploads (copy_experts), KV-host transfers (kvhost), B50LINK relay H2D/D2H and the MTP/commit copies through it; cross-queue ordering by events.
(4) Exact. (5) HotRod: 4K prompt 3.82 -> 3.25 s (-15 %), 16K 15.5 -> 13.5 s (-13 %); unitrace showed 0 of 2,000 copies overlapped a kernel before. Ours: upload is 50 % of ubatch time at ub512,
 so this is the enabling piece for arcint M3 (ring) — together: prefill upload hidden.
(6) Screen: 49152 prompt, first 8 ubatches (GGML_SCHED_TIMELINE=4), A/B env switch; abort if upload ms/ubatch not -10 %.

## H3. Decode: the commit graph left running while the drafter's round runs on its own queue (INTEL.md "Speed work 2026-09-30")
(1) Verifier::commit(wait=false) + commit_finish: the post-verify state commit (KV/GDN state of the accepted rows) is submitted and NOT waited; the MTP drafter's graph runs on its own queue.
 38.3 -> 43.0 tok/s at 2,184 tokens, 46.5 -> 49.8 short (+12 % / +7 %), tokens identical.
(2) Ours: the MTP draft pass (3.75 ms/tok, 18.8 ms/pass = 10 % of decode, 18c2 timeline) is serial behind verify + sampling + rollback. Not checked whether the GDN rollback copy is on the critical path.
(3) Port: in common/speculative.cpp mtp path, launch the draft decode before synchronizing the recurrent-state commit when the commit and draft use different queues
 (draft ctx has its own stream? check). (4) Exact. (5) Upper bound ~ the rollback/commit time ~ 2-5 ms/pass (1-3 %) on 27B; their +12 % is on an engine whose commit was heavier. LOW-MED.
(6) Screen: GGML_SCHED_TIMELINE rows=5: if (commit+rollback ms) < 2 ms/pass abort.

## H4. Profile built from MANY traces (tools/make_profile_mix.py, collect_profile_traces.py, bench/profile_corpus.json = 45 prompts, STRATA_USAGE_DUMP=PATH)
(1) data/expert-profile-sycl.bin ranks experts by an equal-weight mix of per-prompt routing traces, not one summary prompt: leave-one-out hit 71 % (chat/code) / 84 % (summary) vs 60 %
 for the shipped summary profile; +5 %..+64 % decode (mean +21 %) on 12 unseen prompts, identical tokens (B70, 47 % of experts resident).
(2) Ours: LLAMA_MOE_CACHE_SEED from flashnext-0300-hot.tsv; Neon W1 found global pinning loses to LRU (57 % vs 94 % sim). D3: hit 74 -> 84 % gave NO ms/pass change.
(3) Do not port now: our cost is per LAYER-WITH-MISS (91-92 % of layers have a miss every pass), not per miss, so hit rate cannot pay until M1/fused CPU op makes cost ∝ misses.
 After M1: rebuild the seed with equal-weight trace mixing (cheap, exact). (5) conditional on M1.

## H5. Layer-major prefill, expert-major union (perf-ideas #23, #23b; arxiv 2303.06865 FlexGen)
(1) STRATA_PREFILL_LAYER_MAJOR=1: each layer runs ALL chunks before the next layer so each expert is read once per prompt; residual of the whole prompt in pinned host RAM
 (40 KB/token with 4 hyper-connection streams), lend-region cache, O_DIRECT reads. 45k prompt 119 -> 72 s (-40 %), NVMe 286 -> 100 GB.
(2) Ours: chunk-major (llama.cpp ubatch loop): 16.5 GB PCIe expert traffic per 512 tokens => ~1.6 TB for a 49K prompt.
(3) Port: not feasible inside llama_decode without a custom prompt driver; the pragmatic equivalent is arcint M3 (big ubatch via loan). Mark as "alternative if M3 saturates": prompt driver
 that runs attention+router for all chunks of layer l (KV and GDN state are per-layer, carried chunk to chunk), then streams the expert UNION once and runs each expert over all its tokens.
(4) Exact only if the expert GEMM per-row result does not depend on batch composition (verify). (5) -31..-40 % prompt time on their PCIe/NVMe-bound box. effort XL.

## H6. Things HotRod does that we checked and DROP (with the code/doc reason)
 - Disjoint expert cache across two GPUs (DISJOINT_EXPERT_CACHE.md, STRATA_DISJOINT_ADAPT, +15.5 %): needs a helper GPU that caches ANY layer; our -sm layer gives each layer to one card (checked llama_moe_cache layers[il].ig). N/A.
 - Stand-in experts, probabilistic accept: lossy, rejected (token parity).
 - Look-ahead / predictor read-ahead (PREDICTOR-EXPERIMENTS.md): their own conclusion "lead time, not recall, is the limit"; most arms neutral/negative. Keep our H1-candidate async upload as P2 only after M1.
 - Hot/warm/cold SSD tier (64 GB RAM holds all 40 GiB experts); 0.4 s saved-state resume (server feature: slot save/restore; matters for Noevia agents, not engine speed).
 - XMX fused dequant GEMM for IQ experts: they measured 4-5x SLOWER than dequant + oneMKL (INTEL.md); grouped XMX expert GEMM 11-15 % slower. Confirms our dropped r5-k.
 - GPU reads misses over PCIe (--pcie-frac, tested, 0 chosen on RTX 3060 PCIe 3.0): on our Gen5 x8 GPU0 this may differ (see arcint M2).
 - kSpinMax is a safety bound, not a speed knob (our RESULT-neon note stands). Window graphs (whole decode round as one graph, ~53 ms/round): our GGML_SYCL_ENABLE_GRAPH was flat on 27B; for Flash-Next the CPU splits make capture impossible until M1.

## RANKED TOP-5 (HotRod)
1. H1 uncached-hint doorbell helpers (enabler for arcint M1; +10..+40 % via M1).
2. H2 copy-engine queue (+13..15 % prompt alone; enabler for ring prefetch).
3. H5/arcint-M3 prefill ub scale-up (prefill 2x class).
4. H3 commit/draft overlap (1-3 % on 27B, up to 12 % claimed).
5. H4 multi-trace equal-weight seed (after M1).
