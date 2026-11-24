# CODE-READ: Strata (Niko1221/Strata @ 6a6db7f, MIT, CUDA/HIP/Metal + sycl/ + spark/; engine under engine/)
Read: engine/include/strata/kernels/cpu/pool.hpp (protocol comments + job structs), engine/src/kernels/cpu/pool.cpp (head, UMWAIT knobs, CAS word), engine/src/core/expert_cache.cpp (function outline),
engine/src/program/generate.cpp (symbol outline only: res_upload, adapt_fence/adapt_stream, save_profile -> rank_learned_profile; the file is 25k lines), layer.cpp doorbell_init/doorbell_publish references.
Most of Strata's decode mechanisms are documented as ported in arcint (docs/concepts.md "Source: Strata ...") and HotRod; I read those port notes against our fork instead of re-deriving Strata's CUDA. Honest gap: I did not read
generate.cpp's adapt planner body or expert_source.cpp's lend region.
Clone: /srv/noevia-models/b50-scratch/code-read/strata.

## S1. CPU expert pool protocol (pool.hpp / pool.cpp)  -> same as arcint M1 pool, Maya X1
(1) Design statement in the header: a layer is TEN experts vs ONE activation; kernel is DRAM-bound (42.55 GB/s on 6 cores tracks core count); "the pool's job is to keep every physical core reading expert bytes for the whole layer, and to be cheap
 enough that ten dispatches per layer cost less than one expert". Flat batch, not a ring (host must sum all outputs before the next layer). head = ONE 64-bit word epoch|njobs|index; a claim is a CAS that only succeeds for the epoch the worker woke
 for (issue #29: a sleeper that is still "parked" claimed from the NEXT batch). `act` (the quantized activation) is shared read-only across the batch ("saves 480 redundant activation conversions per token"). ExpertJobMulti: one expert for the nt verify tokens that routed to
 it, each token's output bitwise the single-token job's. Workers spin kSpinBeforeSleep then sleep; optional STRATA_POOL_UMWAIT (UMONITOR/UMWAIT, WAITPKG; our Arrow Lake-HX has WAITPKG? unchecked) parks on the epoch cache line.
(2) Ours: ggml_threadpool with generic graph barriers; our FLAT work-stealing (r5-o) fixed the P/E-core static-chunk stall. We measured per-pass CPU time ~75-80 ms independent of thread count (21g).
(3) Port: take the CAS-word + epoch protocol (50 lines) for the fused miss op (arcint M1 / Maya X1); the gain is dispatch count (2-3 pool runs per layer instead of ~10 ggml ops), not less spinning.
(4) Exact. (5) per-dispatch cost target: < one expert (~0.1 ms). (6) Screen: Maya X1(6).

## S2. Expert cache adapt stream, residency table, profile (generate.cpp res_upload / adapt_stream / save_profile / rank_learned_profile; arcint 0042/0046/0070 are the ports)
(1) Residency table = one device array uploaded in one write per adapt round (res_upload); swaps issued on a separate adapt_stream with a fence (adapt_fence) so the compute stream never waits; learned ranking saved at exit and periodically
 (save_profile("periodic"/"exit")) with the xe rule: raw counts blended with the start's ranking as pseudo-counts (lambda 2, 800k prior entries) so a short chat does not wipe the prior.
(2) Ours: llama_moe_cache has seed (LLAMA_MOE_CACHE_SEED) + adapt (ADAPT_EVERY/SWAPS/GAIN) + pinned staging; no save-at-exit learned profile (grep "SAVE" in llama-moe-cache.cpp: none; our seed file is static flashnext-0300-hot.tsv).
(3) Port: write the cache's decayed usage counts at teardown into the seed format and reload next start. Exact (residency only). (5) HotRod measures +21 % mean from a better profile (see strata-hotrod.md H4), but our D3 says hit-rate gains
 do not convert yet (cost is per layer-with-miss). So: conditional on arcint M1. (6) none until M1.

## S3. Doorbell / device-plan windows (layer.cpp doorbell_init/_publish/_ring; elementwise.cu 186-311 is the CUDA kernel)
(1) CUDA: GPU kernel doorbell_publish writes x, ids, weights into cudaHostAllocMapped buffers and rings a sequence number; host spins; GPU wait kernel spins on a host flag. The SYCL form needs the uncached hints (strata-hotrod.md H1) and the OpenCL form is in arcint (kernel_miss_publish / kernel_miss_wait).
 Comment at layer.cpp:1496: "a cloned literal in the doorbell is a silent wrong answer" (they hit a captured-graph literal bug) - for us: a captured SYCL graph would freeze `seq`; pass seq via device memory not kernel argument if we ever graph-capture.
(2)-(6) see arcint.md M1.

## S4. Dropped / not applicable: three-tier SSD store (64 GB RAM holds the whole 40 GiB), conversation snapshots (server feature), TP/NVLink (CUDA), Metal/Spark ports.

## RANKED TOP-5 (Strata)
1. S1+S3 pool CAS protocol + doorbell design (delivered via arcint M1; same item).
2. S2 learned profile save/load (conditional on M1).
3-5. nothing further not already in arcint/HotRod/Maya files.
