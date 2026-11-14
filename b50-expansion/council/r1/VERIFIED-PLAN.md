# Council r1: verified plan (verifier: Fable, 2026-11-14 10:00Z)

Inputs: council/r1/{opus-1..4,research-1..2}.md (all six DONE by 09:56Z). No r0 plan exists.
I checked the cited code on master ad62e04 (`autoengine/engine/llama`) and on branch iq4reorder caa0608, the
27B per-op profile `agents/b50-link-runs/s3-iq4nl/prof+nl/prof-1.tsv` (job 0511), the 048b/048c server logs,
frozen.json, `lscpu`, and the 09:50Z/09:57Z reports of b50-linkstall and b50-prefetch. I ran nothing on the
GPUs. The web sources of the two researchers were not re-fetched; where the tree already answers the question
I judged from the tree.

**Rules that apply to every brief below**
- GPU work only through `~/noevia-work/evals/bin/evalq` (B50 lock, one model at a time, no 09:00-09:30Z jobs,
  job names `0042-<n>-...`). The live test is cancelled (li84), so the GPUs are free now.
- Never stop or restart `noevia-*` containers; no host or kernel changes; nothing in Nextcloud-synced folders.
- New logic in Rust. C++ only for ports and wiring into existing kernels; every C++ change sits behind an env
  switch that defaults to off. Items marked **C++ scope** change an existing SYCL/CPU kernel and need the
  lead's OK on that point before coding.
- Flash-Next speed A/Bs: C1 protocol (drop + prewarm per run, interleaved ABAB, both pairs must agree).
  Flash-Next quality: inside its A/A floor (top-1 0.989, KL 0.0008), smoke >= 8/10. 27B quality: greedy
  3 x 512 byte-identical where the brief says "bit-identical", else G2 pass and smoke >= 9/10.
- Each worker: own worktree `~/noevia-work/autoengine-<name>`, branch `<name>` off master unless stated,
  builds through `~/bin/devrun`, commit locally, report to `agents/b50-lead.INBOX.md`.

## What the checks found (corrections to the council papers)

| Claim | Verdict |
|---|---|
| opus-1: fused iq4_xs gate+up = 28 calls x 430 us = 12.0 ms/pass; GET_ROWS 116 calls = 2.12 ms/pass | Correct (prof-1.tsv: 2240 calls / 80 passes, 430.2 us; 9292 calls, 169.6 ms). |
| opus-1: iq4reorder leaves IQ4_XS gate+up pairs on the plain kernel | Correct (iq4ro ggml-sycl.cpp:5596 `reorder_pair` is q4_K/q5_K only; mmvq.cpp:3393 has only Q4_K/Q5_K cases; the IQ4_XS reorder structs exist at vecdotq.hpp:395, 2023). |
| opus-1: "29-32 t/s on the 27B" from stacking ideas 1-4 | Not accepted as a target. Each estimate is an upper range and they are not independent. Quote nothing until ABABs exist. |
| opus-2: 27B decode with f16 KV takes the TILE kernel with ncols2 = 2 | Correct (oneDNN needs >= 32 rows, fattn-onednn.cpp:15/102; fattn-tile.hpp:1196-1212). The existing profile supports the gain: 3-row FA at kv 3840 costs 107 us for 7.9 MB of unique K+V per card, about 75-95 GB/s, well under the 200 GB/s the mat-vecs reach. |
| opus-2: 27B prefill exchange costs ~5 ms per allreduce, ~25 % of prefill | Correct, and already measured: ALLREDUCE rows1024 = 5.45 ms per call, 130 per ubatch = 0.71 s of a 2.49 s ubatch (28 %). Its "go gate" is met without a new run. |
| opus-2: BF16 exchange truncates and is asymmetric between the cards | Correct (ggml-sycl.cpp:8457-8463, 8478-8480). It is upstream behaviour and prefill-only. `GGML_SYCL_AR_BF16_MIN` does not exist; it would be new. |
| opus-2: debug env `GGML_SYCL_DEBUG_SPARSE_FA` | Wrong name. It is `GGML_SYCL_SPARSE_FA_DEBUG` (ggml-sycl.cpp:524). |
| opus-2 #5: chunked DeltaNet kernel | Fails its own gate on existing data: GATED_DELTA_NET prefill = 2.6 ms x 48 layers = 127 ms per 2.49 s ubatch = 5 % (< 8 %). |
| opus-3: static thread split in CPU MUL_MAT_ID | Correct in substance (ggml-cpu.c:1710-1750; the cited line 1566 is off). Each thread takes one fixed slice per expert and breaks, so the op ends with the slowest thread. CPU is 8 P + 16 E cores, server runs `-t 16` unpinned. |
| opus-3: expert upload re-done per prefill ubatch, with a queue drain | Correct (llama-context.cpp:3799 ff.: ids read + `ggml_backend_synchronize`, then `tensor_set_async` from the mmap). The 12.3 GB/s rate is derived from one layout change (ncm42 vs ncm34), so treat "2/3 of prefill is upload" as an estimate until the microbenchmark. |
| opus-3: 32-token TTFT cliff | Supported by a second log: 048b shows 25 tokens in 757 ms but 49 and 56 tokens in 1742 and 1730 ms. |
| opus-3 #4: radix top-k ties cause Flash-Next's run-to-run differences | The tie code is as described (topk-radix.cpp:139-142). But b50-prefetch (09:57Z) found prompts of 24-31 tokens already differ at step 0, long before the indexer top-k can matter. So this is at most a second source. Bisect first. |
| opus-4: prewarm is one thread, rank order, 4 MiB reads | Correct (cachectl.rs:164-195). |
| opus-4: first Flash-Next requests 7784 / 1742 / 1730 ms are a warm-up penalty | Partly wrong. 7784 ms is first-request cost. 1742 and 1730 ms are 49- and 56-token prompts on the offload path (the cliff above), not warm-up. The warm-up gain is ~6-7 s on request 1 only. |
| opus-4: planner physics path caps memory at 31 GB and never sets `--cache-ram` | Correct (planner.rs:214-217, 634-635, 675). |
| research-1 #2, #6; research-2 #2 | Already in our tree (XMX multi-column knobs at ggml-sycl.cpp:483-486, fused gate+up GLU, oneDNN SDPA prefill attention at fattn.cpp:137). |

## Accepted items, ranked by gain per effort

### Wave 1: start now

**1. Flash-Next flags sweep (no code)** - source: opus-3 #2 stage 0, #3 stage 0; opus-2 #2 step 0b; opus-1 #2 (Flash-Next part)
- Goal: four env/flag A/Bs on the frozen Flash-Next config, each its own interleaved arm set.
  (a) `GGML_OP_OFFLOAD_MIN_BATCH` in {32, 64, 96, 128} against prompt lengths {24, 32, 40, 48, 64, 96, 128, 192}:
  expected TTFT 1.8 s -> 1.0-1.3 s for 32-63-token turns.
  (b) `-t` {8, 12, 16} x `--cpu-mask` {P-cores 0xFF, none}: expected up to +5-10 % decode. Do not use
  `--cpu-strict 1`, a raised `--poll` or priority flags (Kev, Laya and embeddings share the CPU), and never more
  than 16 threads.
  (c) `GGML_SYCL_SPARSE_FA=1 GGML_SYCL_SPARSE_FA_DEBUG=1` at 32K and 64K: correctness of the existing 1-row
  gather on this model, no "OVERFLOW" lines. This is the gate for item 7.
  (d) `LLAMA_MTP_DRAFT_VOCAB=98304` (then `+LLAMA_MTP_DRAFT_TYPE=q4_0`): first confirm the load log says
  "MTP draft head trimmed to" and that the target model is not trimmed.
  (e) `-ub 4096 -b 4096` prefill A/B (already planned under li67, never run): this is the zero-code competitor
  to item 10; watch the SYCL1 compute buffer.
- Worker: Opus medium. Worktree `autoengine-fnflags` (job scripts and result notes only).
- Files: `state/` job scripts, `rules.json` measured_best env/flags for whatever passes, ITERATIONS rows.
- Tests: (a) 3 repeats per cell; G2 on 8 prompts of 32-120 tokens at the chosen cutoff vs 32.
- GPU check: 2-3 evalq jobs, prewarmed, C1.
- Ship: (a) the chosen cutoff has lower median TTFT than 32 at every length below it and is not higher above it,
  quality inside the A/A floor. (b), (d): >= +5 % (b) or >= +2 % (d) @4K in both pairs, acceptance within -0.03.
  (e) prefill >= +15 % in both pairs with no allocation error. Winners go into rules.json; no code merge needed.

**2. 27B profile and flags sweep (no code)** - source: opus-2 step 0; opus-1 #4, #5 step 0; research-2 #1, #7; opus-4 #2 (27B part)
- Goal: one measurement worker that settles five questions.
  (a) `GGML_SYCL_OP_PROFILE=1` on the frozen 27B at 4K, 32K and 128K (decode ms per pass and prefill ms per ubatch
  by op). This sizes item 6 and re-checks item 5.
  (b) `test-backend-ops perf -o MUL_MAT -b SYCL0` for the 27B per-card shapes at n = 1, 2, 3 over
  `GGML_SYCL_XMX_MAX_COLS` {0, 2, 4, 8}, `GGML_SYCL_XMX_GLU_MAX_COLS`, `GGML_SYCL_PRIORITIZE_DMMV`: GB/s per shape.
  (c) Runtime env matrix: first log which Level Zero adapter is in use (`SYCL_UR_TRACE=1`), then
  `UR_L0_USE_IMMEDIATE_COMMANDLISTS` 0/1/2, `UR_L0_BATCH_SIZE` {0, 4, 16, 64}, `UR_L0_REUSE_DISCARDED_EVENTS`
  (BACKLOG P4, never measured). Expect little; a null result closes P4.
  (d) Per-pass host gap split (graph build, logits copy, sampling) with the server timers: only a number, no code.
  (e) `--load-mode dio` on the 27B: cold load time and page-cache growth, mmap vs dio.
  Also run the same profile once on Flash-Next at 4K and 64K (FA and MUL_MAT_ID ms) for items 7 and 10.
- Worker: Opus medium. Worktree `autoengine-prof27` (scripts and notes only).
- Tests: three repeats per sweep cell, CV < 3 %.
- GPU check: 2 evalq jobs on the 27B (about 20 min each) plus one short Flash-Next profile job.
- Ship: a table in `research/R1-PROFILE.md`. An env winner ships only after a 27B ABAB >= +1.5 % @4K in both pairs
  with greedy 3 x 512 byte-identical. `dio` ships as a planner flag if cold load <= 0.5x and output is
  byte-identical.

**3. Cold start: parallel prewarm, cold-start yardstick, fault attribution (Rust, no GPU to build)** - source: opus-4 #1, #5; opus-3 #5
- Goal: Flash-Next prewarm 36 s -> about 9 s; a measured cold-start number; decidable G0 fault counts.
- Worker: Opus medium. Worktree `autoengine-cold`.
- Files: `rust/cachectl/src/lib.rs` (new `prewarm_plan`: sort by shard and offset, merge, split over N threads),
  `rust/cachectl/src/bin/cachectl.rs` (`prewarm --threads`, default 8; `residency` pages added per tensor class
  between two snapshots); `ae/bench.py` + `ae/c1.py` (probe `cold`: t_load, t_prewarm, t_healthy, TTFT and decode
  of request 1 vs requests 3-5, parsed from server.log); `tools/g0_report.py` (gate on expert-class faults, print
  the n-gram-table faults separately); `tools/live_run.py` (start prewarm and container together); YARDSTICK.md.
- Tests: unit test that `prewarm_plan` covers exactly the old byte set with no overlap; parser unit test on the
  saved 048b/048c logs (must give 17.6 s / 18.5 s load, 1736 / 7784 ms first request).
- GPU check: none to build. Then one host-only I/O timing (drop the CPU-expert class, old vs new prewarm, ABAB,
  under `ionice -c3`) and one C1 run of the frozen Flash-Next config with the new prewarm.
- Ship: prewarm secs <= 0.35x old with equal or higher resident bytes; @4K within noise of 18.5; the fault split
  sums to within 10 % of measured major faults.

**4. Reordered fused gate+up for IQ4_XS (C++ wiring on a port)** - source: opus-1 #1
- Goal: move the 27B's largest slow block (12.0 ms per pass at ~110 GB/s) onto the reordered kernel. Expected
  +2.8-4.9 % on the 27B, on top of iq4reorder itself. No effect on Flash-Next.
- Worker: autoengine (it owns branch iq4reorder and job 0527), or an Opus medium worker in worktree
  `autoengine-iq4glu` off iq4reorder caa0608.
- Files: `ggml/src/ggml-sycl/mmvq.cpp` (`ggml_sycl_mul_mat_vec_q_glu_reorder`: add the IQ4_XS case);
  `ggml-sycl.cpp` `ggml_sycl_mul_mat_glu_fused` (:5596: same-type IQ4_XS pairs become `reorder_pair` when
  `GGML_SYCL_IQ4_REORDER` is set); `tests/test-backend-ops.cpp` (fusion cases IQ4_XS, m 8704, k 5120, n 1..8).
  Mixed-type pairs stay on the plain kernel.
- Tests: test-backend-ops MUL_MAT on SYCL0/1 with the switch at 0 and 1, all OK.
- GPU check: op profile shows fused iq4_xs < 300 us per call; 27B ABAB on the frozen config.
- Ship: >= +2.5 % @4K in both pairs over iq4reorder alone, G2 pass, smoke >= 9/10. Output is not bit-identical
  (summation order), so the full 27B quality gate applies.

**5. 27B prefill: pipelined large-message exchange (Rust logic, risky)** - source: opus-2 #3
- Goal: cut the 5.45 ms per prefill allreduce to about 2-2.5 ms by chunking and running the two copy directions
  at once. Expected 27B prefill +12-18 % (411 -> 460-485 t/s), 128K prompt about 50 s shorter. Decode untouched
  (messages under 1 MB keep today's path). Bytes are unchanged, so the result must be bit-identical.
- Worker: Opus **high** (stale-data class of bug, as in li72). Worktree `autoengine-xpipe`, branch off
  b50-linkstall ad49a5d so it builds on the fixed relay.
- Files: `rust/b50-link/src/xchg.rs` (large-message chunked mode with its own ordering tests and a fault
  injection hook); `ggml-sycl.cpp` `ggml_sycl_comm_exchange` and the BF16 allreduce at :8448-8499 (call site and
  a second in-order queue per device only); switch `GGML_SYCL_XCHG_CHUNKS`, default off. Keep the D2H host waits
  (Level Zero event-leak note at :8380).
- Tests: Rust harness without a GPU (simulated two-card queues): byte-identical output for 32K, 1M, 5.2M and
  5.2M + 7 elements with chunks 1 vs 4; delayed-completion injection gives identical output; forced allocation
  failure falls back to today's path.
- GPU check: 27B ABAB on prefill (ae-speed pp and fit128k pp); greedy 3 x 512 byte-identical on vs off.
- Ship: >= +8 % prefill in both pairs, decode within +-1 %, smoke 9, byte-identical output.
- Separate, optional follow-up (changes output, so it needs the quality gate, not an identity check): an 8K-prompt
  KL comparison of truncating BF16 vs round-to-nearest vs FP32 exchange. Ship rounding only if KL improves.

**6. 27B long context: read each KV head once per verify pass (C++ scope, risky)** - source: opus-2 #1
- Goal: pad the GQA ratio 6 up to an 8-wide tile and put all verify rows in one block, so each KV head is streamed
  once per pass instead of six times. Expected 128K decode 13.1 -> 16-17 t/s (+25-30 %), +7 % at 32K, ~0 at 4K.
- Worker: Opus **high**. Worktree `autoengine-fagqa`. Start coding now; item 2(a) gives the exact FA ms at
  32K/128K before the GPU check.
- Files: `ggml/src/ggml-sycl/fattn-tile.hpp` (`flash_attn_tile` head mapping and masked padded heads;
  `launch_fattn_tile_switch_ncols2` and `switch_ncols1` behind `GGML_SYCL_FA_GQA_PAD`, default 0);
  `flash_attn_combine_results` in fattn-common.hpp; `tests/test-backend-ops.cpp` (hs 256, nh 2, nr2 6,
  kv {512, 4096, 32768}, nb {1, 2, 3, 4, 8}, mask, f16). Verify first that a (256, 256, 32) tile config exists in
  the thread/batch tables; I could not confirm it by grep.
- Tests: test-backend-ops FLASH_ATTN_EXT all OK with the switch at 0 and 1; perf mode at kv 131072, nb 3.
- GPU check: 27B ABAB with fit128k speed @128K, a 32K probe and ae-speed @4K.
- Ship: >= +15 % @128K in both pairs, @4K >= -1 %, G2 pass, smoke >= 9, needle 3/3 @128K, acceptance within
  +-0.02. Drop the item if item 2(a) shows FA already above ~120 GB/s on unique bytes at 128K.

### Wave 2: start when the named gate is met

**7. Flash-Next long context: sparse attention for verify rows (C++ scope)** - source: opus-2 #2. Gate: item 1(c) clean.
- Goal: let the existing sparse gather serve 2-4 rows, so MTP verify passes stop reading all KV cells. Expected
  128K decode 10.1 -> 11-12.5 t/s, +4-10 % at 64K, nothing below ~13K.
- Worker: Opus medium. Worktree `autoengine-sparsefa`.
- Files: `ggml/src/ggml-sycl/fattn-sparse.cpp` (`sparse_fa_applicable` :141 row limit via
  `GGML_SYCL_SPARSE_FA_MAX_ROWS`; `sparse_fa_compact_mask` keeps a cell that is finite in any row, in index order,
  not atomic arrival order); `tests/test-backend-ops.cpp` (nb {1..4}, kv {8192, 32768}, n_kv_max {512, 2048});
  rules.json env for Flash-Next.
- GPU check: Flash-Next ABAB at 32K and 64K plus fit128k speed; needle @32K and @64K.
- Ship: >= +8 % @64K in both pairs, @4K unchanged, quality inside the A/A floor.

**8. CPU expert mat-mul: dynamic work split (C++ scope, bit-identical)** - source: opus-3 #3 stage 1. Gate: item 1(b) done, so the baseline uses the best thread flags.
- Goal: one shared queue of (expert, 16-row chunk) work items when the batch has <= 4 rows, so fast cores take
  more work and one preempted thread no longer holds the op. Expected +5-15 % Flash-Next decode (estimate) and a
  smaller @4K spread.
- Worker: Opus medium. Worktree `autoengine-mmiddyn`.
- Files: `ggml/src/ggml-cpu/ggml-cpu.c` (`ggml_compute_forward_mul_mat_id`, the block at :1700-1750, behind
  `GGML_CPU_MMID_DYNAMIC`, default off); a CPU-only bench case in tests/ with the Flash-Next shapes
  (n_as 512, n_used 10, 512x2560 and 2560x512, the six expert quant types, n = 1, 2, 3).
- Tests: bitwise-equal output static vs dynamic; dynamic <= 0.85x static time at the best thread count.
- GPU check: Flash-Next ABAB (C1), dynamic 0 vs 1.
- Ship: >= +5 % @4K and short in both pairs, output identical inside what Flash-Next can show (A/A floor).

**9. "Ready means warm": routed warm-up and a persistent kernel cache** - source: opus-4 #3. Gate: item 3's cold probe exists.
- Goal: move the first-request cost (7.8 s on Flash-Next, 1.7 s on the 27B) to before `/health`. The second and
  third slow requests in 048b are item 1(a)'s cliff, not this.
- Worker: Opus medium. Worktree `autoengine-warm`.
- Files: `src/llama-context.cpp` `set_warmup` (:2177, `AE_WARMUP_ROUTED` guard like the sink's);
  `common/common.cpp` warm-up block (one prompt-like ubatch plus one draft + verify step, then clear the main and
  the draft context); `rust/ae-plan/src/planner.rs` (:675, :797 `no_warmup`, env, and a named docker volume with
  `NEO_CACHE_PERSISTENT`, `NEO_CACHE_DIR`, `SYCL_CACHE_PERSISTENT`, `SYCL_CACHE_DIR`, on our own containers only);
  `ae/launch.py`; Python planner parity.
- GPU check: the cold probe, fresh container, 5 identical 58-token requests, both models; and two starts with the
  volume to size the JIT share. Drop the volume if that share is < 0.5 s.
- Ship: request 1 TTFT <= 1.3x the median of requests 3-5; 27B greedy tokens identical to a no-warm-up run;
  report time-to-healthy and time-to-first-token.

**10. Flash-Next prefill: pinned, overlapped expert upload (Rust ring + wiring, risky)** - source: opus-3 #1; research-2 #5. Gate: item 1(e) result and the microbenchmark below.
- Goal: expert uploads at link speed and overlapped with compute. Claim only >= +40 % prefill until measured.
  If `-ub 4096` already removes most of the cost, shrink this to the pinned source only.
- Worker: Opus **high**. Worktree `autoengine-mmidup`.
- Files: `rust/b50-link/src/ring.rs` (reuse the upload ring); `ggml-sycl.cpp` `ggml_backend_sycl_set_tensor_async`
  (:6688); `src/llama-context.cpp` `sched_copy_experts` (:3799); `ggml-backend.cpp`
  `ggml_backend_sched_compute_splits`; switch `GGML_SYCL_MMID_UPLOAD`, default off. Reserve the extra buffer
  before the draft context (the 045b lesson).
- Tests: no-model microbenchmark first (0.85 GB from prewarmed mmap pages, today's path vs ring with 1/4/8 filler
  threads; go only at >= 22 GB/s); delayed-completion injection gives identical output; forced ring failure
  falls back.
- GPU check: the microbenchmark job, then Flash-Next ABAB (C1).
- Ship: prefill >= +30 % in both pairs, decode within +-2 %, no allocation errors, quality inside the A/A floor.

**11. 27B draft head trim under tensor split** - source: opus-1 #2 (27B part). Gate: item 1(d) shows the trim costs no acceptance on Flash-Next.
- Goal: the draft step multiplies by 98,304 rows instead of 248,320. Expected +4.4-5.7 % on the 27B if acceptance
  holds. The verify step is exact, so greedy output must stay byte-identical.
- Worker: Opus medium. Worktree `autoengine-trimts`.
- Files: `src/llama-model.cpp` (:2173 trim creation with the head's split state, :2302 fill from a whole-tensor
  read); `src/models/qwen35.cpp` (:639-644 skip pad + mask under split, return K-wide logits);
  `src/llama-context.cpp` (host fill of -INF above K).
- GPU check: 27B loads with tensor split + trim; greedy 3 x 512 byte-identical trim on vs off; ABAB @4K.
- Ship: >= +3 % @4K in both pairs, acceptance within -0.03 on prose and on a code prompt, smoke >= 9/10.

**12. Fold the DeltaNet state gather into the kernel (C++ scope, bit-identical)** - source: opus-1 #3
- Goal: remove 116 GET_ROWS per pass (2.12 ms per card). Expected +1.7-2.4 % on the 27B.
- Worker: Opus medium, after items 4 and 11 (same files are busy). Worktree `autoengine-gdngather`.
- Files: `ggml-sycl.cpp` graph_compute fusion matcher next to the GDN + CPY fusion; `gated_delta_net.cpp` state
  load by row index; `tests/test-backend-ops.cpp` (identity row, non-identity row, n_seqs 1/2).
- Ship: greedy 3 x 512 byte-identical with MTP on; GET_ROWS of `cache_s_l*` gone from the profile; ABAB >= +1.5 %.

**13. Planner memory model from the GGUF (Rust)** - source: opus-4 #4
- Goal: the physics path stops emitting a 31 GB cap and sets `--cache-ram`, load mode and warm-up itself. No gain
  on the two measured models; about +30 % @4K for any MoE model without a measured_best entry, and fewer
  watchdog trips.
- Worker: Opus medium (or Sonnet medium: the brief in opus-4.md is detailed). Worktree `autoengine-planmem`.
- Files: `rust/ae-plan/src/planner.rs` (`mem_limit`, `ram_budget`, :665-675, :797-818, `base_config`),
  `model.rs`/`gguf.rs`, `rules.json`, `ae/launch.py`, `ae/planner.py` (parity).
- Tests: Rust unit tests on the real Flash-Next header (mem_limit in [46, 54] GB, cache_ram 2048); parity suite.
- GPU check: one C1 run of the physics pick with measured_best disabled.
- Ship: @4K within 5 % of the frozen config.

**14. Flash-Next determinism: bisect first** - source: opus-3 #4. Hand to b50-prefetch, which already has a lead.
- Goal: name the first op that differs between two identical launches. Build `tools/node-hash` (Rust driver +
  small eval callback writing name, op, hash per node). Fix what it names. The radix top-k ordered-scan fix
  (topk-radix.cpp:131-145, 425-437) goes in only if the bisect or a tie-heavy test shows it differs.
- Ship: two fresh launches give identical greedy text and logprobs on a 30-token and on the 32K prompt.

## Rejected or held (one line each)

- opus-1 #5 steps 1-2 (device top-k under tensor split, both draft steps in one graph): held; no measurement of
  the host gap yet (item 2(d) provides it) and step 2 is large new C++.
- opus-2 #4 (skip fully masked KV tiles in Flash-Next prefill): held until item 7 is measured and its own
  microbenchmark shows >= 1.3x against oneDNN; M-L effort for a 128K-only gain.
- opus-2 #5 (chunked DeltaNet prefill kernel): rejected, the existing profile puts the op at 5 % of prefill,
  under its own 8 % gate, for L effort.
- opus-3 #2 stage 2 (per-expert GPU/CPU split of an offloaded batch): held until item 1(a) and item 10 show what
  is left.
- opus-3 #4(a) as the cause of the nondeterminism: not accepted as stated (see corrections).
- research-1 #1 (ik_llama graph split): rejected, CUDA scheduler code, gain unverified for two cards, and our
  tensor split plus b50-link already cover the sync points.
- research-1 #2 (XMX multi-column MMVQ): rejected as a port, already in the tree; its knobs are swept in item 2(b).
- research-1 #3 (SP-MoE draft-driven prefetch) and #4 (DraftExpert): rejected, b50-prefetch measured that the
  live config reads nothing from the SSD once warm and an id predictor saves 0.4-0.8 %; code licences unknown.
- research-1 #5 (KTransformers AVX2 kernels): rejected, needs its own int4 repack, which is a requantisation.
- research-1 #6 (fused gate+up): rejected, already in the tree (ITERATIONS 00:05Z); paper licence unknown.
- research-1 #7 (Hadamard KV transform) and any KV quantisation: rejected, lossy and against the KV rule.
- research-2 #2 (oneDNN XMX flash attention): rejected, already the default prefill path in our tree.
- research-2 #3 (oneDNN on/off A/B for BF16): rejected, branch bf16nc already targets the BF16 path directly.
- research-2 #4 (XMX prefill kernels for quantised weights): rejected for now, a hard new kernel with no profile
  behind it; revisit with item 2(a).
- research-2 #5 (pinned staging): folded into item 10.
- research-2 #6 (fixed GPU clocks, xpu-smi): rejected, it changes host GPU state that production shares.
  Reading the frequency during a profile is fine.

## Suggested seats

Wave 1 has six briefs. Items 1 and 2 share the GPU queue and are mostly waiting, items 3-6 are code first.
Suggested: items 1, 2, 3 at Opus medium; item 4 to autoengine; items 5 and 6 at Opus high. Start wave 2 items as
their gates clear and seats free up, in the listed order. Every merge: tests, GPU check, quality gate, then merge
commit to master.
