# CODE-READ: Oceanus adaptive KV streaming (RaymondHuang210129/llama.cpp-adaptive-kv-streaming, branch feature/adaptive-kv-stream-v3 @ efee167, MIT, CUDA only)
Read: src/llama-kv-stream-layer-lease.cpp (header + transfer class, 1152 lines skimmed), src/llama-kv-stream-policy.cpp (outline of all functions, 442 lines), file inventory of
src/llama-kv-stream-*.{cpp,h} (resident 3108 lines, host 502, publication 494, mtp-proxy, binding), benchmarks/find-max-arena.py (name/purpose only).
NOT read line by line: the 3108-line resident manager and CUDA kernels (CUDA-only; q8_0 path is the only one allowed by owner rule).
Clone: /srv/noevia-models/b50-scratch/code-read/adaptive-kv.

## O1. Mechanism as the code shows it
 - Full KV history in host RAM (llama_kv_stream_host); VRAM has per-layer RESIDENT pages + one shared PREFETCH RING of pages; page geometry from the shared quant layout (policy.cpp: "Derive the fixed page budget from the shared
   quant geometry, reserving conversion first"; layout "ring first, then compact per-layer planes, then aligned conversion scratch").
 - llama_kv_stream_policy proposes per-layer quotas + feedback cursors; "concentrated placement" gives early-needed layers resident capacity; hysteresis counters (increment() saturating) decide promote/demote; the
   runtime adapter owns transactional publication and GPU ordering (llama-kv-stream-publication.cpp).
 - llama_kv_stream_transfer (layer-lease.cpp): its own backend queue + 4 events (before/after/reader/handoff) so page copies for layer l+1 run on a second queue while layer l computes; borrowed storage is leased from the backend
   memory pool (ggml_backend_memory_lease).
 - V2: the MTP/DFlash drafter uses the same KV streams through llama-kv-stream-mtp-proxy (no duplicate draft KV). V3: parallel slots packed into one working set.
## O2. Ours
 Both models keep 100 % of q8_0 KV on-card at 262,144 without YaRN (RESULT-neon line 400: 27B 14.28 GiB GPU0 h=0; Flash-Next 4.64 GiB q8_0 KV). Our kvhost-split (host KV layers, CPU attention) was superseded by
 h=0 at 241,664/262,144 (Exp 16). Streaming dense KV over PCIe per decode pass: 27B 262K q8_0 is ~2.3 GB of KV over all 16 attention layers => 90+ ms at 25 GB/s (GPU1 x4: 330 ms); it would only trade expert room for
 KV room that is already enough. Their reported 5070 Ti case is a 16 GB card with NO on-card room; ours has 32 GB total.
## O3. Verdict: SKIP (confirmed at code level)
 - Exact only for the fully-resident or full-stream form; their gains come from selective residency (policy "feedback" = which pages the attention actually needs), i.e. the lossless part is just "stream everything", which loses to residency for us.
 - q8_0-only constraint satisfied but CUDA events/queues (ggml_backend_event_*) are the only transport; SYCL would need L0 events + a copy-engine queue (see strata-hotrod.md H2) - same enabler as prefill ring.
 - One portable idea: the MTP proxy (draft context reads the target's KV rows instead of owning a copy). Our MTP head has its own q8_0 KV (-ctkd q8_0) for ONE layer: 1/48 (Flash-Next) / 1/65 (27B) of KV, <100 MB at 262K. Not worth it.
## RANKED TOP-5 (Oceanus)
1. Nothing to port for speed. (record: re-check only if a future model's KV stops fitting on 2x16 GB at q8_0.)
2-5. (n/a)
