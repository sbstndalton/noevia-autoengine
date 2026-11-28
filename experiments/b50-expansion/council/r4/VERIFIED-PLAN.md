# Council r4: verified plan (verifier: Fable, 2026-11-14 ~20:05Z)

Inputs: council/r4/{opus-1..4,research-1..2}.md (all six DONE by 19:59Z).

What I checked myself, on autoengine master 7b6fd873 (`engine/llama`, `rust/`):
- the cited code for every accepted item and for every rejection that rests on code;
- the 27B per-op profile `agents/r1-flagsweep-27b-runs/prof-report.md` (4K / 32K / 128K), ITERATIONS rows 13:23Z (kv-once),
  19:35Z of 11-13 (CPU expert grouping) and 19:40Z (hygiene), `agents/b50-link-runs/s2-step0/results.jsonl`;
- 182 short-prompt lines in `state/demoq/server-27b-*.log`, the checkpoint line in `state/topkmask/ab/fit-off.r1/server.log`;
- branches bf16nc (438db1e) and b50-prefetch (the deterministic switch), the worker STATUS files, `evalq status`, `free -g`.

I ran nothing on the GPUs, started no containers and queued no jobs. I did not re-fetch the researchers' web sources (both
researchers say they read search summaries only). I did not re-derive opus-4's Flash-Next first-request numbers (N6), the
start-up time clusters (N7) or opus-3's lscpu facts.

**Queue reality.** One job is running and 10 are queued (0603 running; 0610-0613, 0710, 0720, 0721, 0750, 0903, 0904). So wave 1
is code-only first. Its new GPU jobs are listed under "Suggested seats" (three short ones without a model or for flags, one
27B job for item 3, and Flash-Next / turn jobs for items 5 and 6); everything else rides on jobs that are already queued.

**Rules for every brief** (unchanged from r3)
- GPU work only through `~/noevia-work/evals/bin/evalq` (B50 lock, one model on the GPUs at a time, no 09:00-09:30Z jobs, one
  queued job per worker, <= 60 min per job). Speed runs are void if marked NOISY. Flash-Next speed A/Bs use C1 (drop + prewarm
  per run, interleaved ABAB, both pairs must agree).
- Image builds use master's build script (build.lock, E-cores, own container name). Remove own build leftovers at DONE.
- Never stop or restart `noevia-*` containers. No host or kernel changes. Nothing in Nextcloud-synced folders. Do not edit
  `state/live/frozen.json`.
- New logic in Rust. C++ only for ports and for wiring into existing code, every C++ change behind a switch that defaults to
  off. Items marked **C++ scope** add logic to existing C++ and need the lead's OK on that point first.
- Quality: Flash-Next inside its A/A floor (top-1 0.989, KL 0.0008), smoke >= 8. 27B: greedy 3 x 512 byte-identical where the
  brief says so, else G2 pass (top-1 >= 0.99, KL <= 0.005) and smoke >= 9.
- Worker setup: worktree `~/noevia-work/autoengine-r4-<name>`, branch `r4-<name>` off current master unless stated, builds
  through `~/bin/devrun`, local commits, reports to `agents/b50-lead.INBOX.md`.
- Gains are single-item estimates. They do not add up, and none may be quoted before its own measurement.

## What the checks found

| Claim | Verdict |
|---|---|
| opus-1 #1 / opus-2 #1: the XMX decode attention kernel accepts only q4_0 / q8_0 K/V, so the 27B's F16 cache runs TILE | **Correct.** `ggml_sycl_flash_attn_ext_dpas_supported` (fattn-dpas.cpp:35-97) tests `K->type != Q4_0 && != Q8_0`; head sizes 64/96/128/256/512, <= 31 query rows, <= 32 query heads per KV head; `fa_dpas_f16` exists (:142) and is used for P.V (:526); the DPAS check sits before oneDNN and TILE (fattn.cpp:250); `GGML_SYCL_FA_DPAS` defaults to 1. |
| Same items: attention is 36.8 % of 27B decode at 128K; calls 2,408 / 2,453 us (3 rows), 3,053 / 3,065 us (1 row); 638 us at 32K; 104 us at 4K | Correct (prof-report.md lines 108-127, 71-85, 43). The profile syncs per op, and r2-mtpmerge showed that such a profile can overstate a saving. Both papers' +10-16 % is therefore an upper estimate. |
| Same items: kv-once showed TILE is arithmetic-bound at 3 rows | Correct as far as the numbers go (ITERATIONS 13:23Z: 1 row 3,104 -> 1,354 us, 3 rows 3,290 -> 2,715 us). Whether the XMX kernel reaches the byte limit at 18 rows is not known; the papers' step 0 measures it on the existing q8_0 kernel. |
| kv-once was dropped against a **+15 % @128K** gate, with acceptance 0.561 -> 0.516 | Correct, and neither paper says it. Their ship line (+8 %) is below the lead's earlier bar. Item 3 below keeps +8 % as my proposal and flags it for the lead. |
| opus-1 #2: both exchange paths wait for both D2H copies before either upload | Code correct (ggml-sycl.cpp:8268-8279; xchg.rs relay loop waits card 0 then 1, copies both, signals both go events). |
| opus-1 #2: per-direction order takes one slow-link crossing off GPU1's path | **Not supported.** Each device has one in-order queue (R2-AUDITS, ITERATIONS 14:25Z), and GPU1's upload is enqueued behind GPU1's own D2H on it. GPU1's input still arrives after its slow D2H plus its slow H2D. What the new order can save is the host memcpy and one wake-up, a few us per exchange. |
| opus-1 #3 / opus-2 #2: the GPU does no math during the 27B prefill exchange; the meta backend submits subgraph i+1 only after the allreduce returns | Correct (ggml-backend-meta.cpp:2535-2562). |
| opus-2 #2: wide prefill matmuls dequantise the whole weight to f16 on every call | Correct (`GGML_SYCL_FG_MAX_N = 64`, fused-gemm.hpp:46, :75; `to_fp16_sycl` into a pool buffer, ggml-sycl.cpp:3381-3390). The 0.16-0.2 s per ubatch is the paper's estimate. |
| opus-2 #2: null exchange gives 451.9 -> 582 t/s prefill | First number confirmed in results.jsonl (legacy-nohead k4 451.9); I did not read the null arm. `xpipe.rs` is not on master: r1-prefill-xchg is unmerged and its x2 job (0603) is running now. |
| opus-2 #3: 32 checkpoints per slot, one per turn, counted only when a state moves to the prompt cache | Correct (common.h:663-665; server-context.cpp:4556-4561; server-task.cpp:1767-1778; flag at arg.cpp:1692). 112.610 MiB per Flash-Next checkpoint confirmed (fit-off.r1 server.log:643). The 27B's ~170 MB is an estimate. |
| opus-2 #4: the recurrent memory keeps `n_rs_seq + 1` snapshots and every ubatch writes them | Correct (llama-memory-recurrent.cpp:102; gated_delta_net.cpp:142-146; llama-graph.cpp:4338-4343; `n_rs_seq` from the draft setting, common.cpp:1749). |
| opus-3 #1: with oneDNN off, multi-column BF16 falls to a branch that converts the whole weight to f32 per call | Correct (ggml-sycl.cpp:3323-3345 needs `g_ggml_sycl_enable_dnn`; the F32 branch :3415-3445). bf16nc routes 2..8 columns away before that (branch bf16nc, ggml-sycl.cpp:5275, dmmv.cpp:2018). "DNN off costs 15 % decode" is b50-prefetch STATUS line 7. |
| opus-3 #1(c): `GGML_SYCL_DNN_DETERMINISTIC` is wired, never compiled | Correct (branch b50-prefetch, gemm.hpp:61-68). It covers the GEMM wrapper only. `GGML_SYCL_ENABLE_DNN` and `GGML_SYCL_FA_ONEDNN` are separate switches (ggml-sycl.cpp:472-473), so arm (b) may leave the oneDNN attention on. The job must log which attention kernel prefill takes. |
| opus-3 #2: a CPU expert used by 3 rows is decoded 3 times | **Correct.** `ggml_compute_forward_mul_mat_id_one_chunk` (ggml-cpu.c:1495-1555) calls `vec_dot(..., 1)` per (weight row, activation row). The 11-13 19:35Z note ("weights are read once per batch") is about cache tiling and does not contradict it: the bytes are read once, the grid decode is done per row. |
| opus-3 #3: idle CPU workers spin during the GPU window; static slices map worker to row slice | Correct (ggml-cpu.c:3233-3245, :1720-1723). The window length and the DRAM-bound share are unmeasured. |
| opus-4 N1: 27B short prompts have a flat ~310-340 ms floor | Correct: 182 prompts of <= 35 tokens, mean 337 ms, min 275, max 463 (the paper says 394). |
| opus-4 N2, N3, N4: three decodes and two checkpoints per short turn; cache save on the next task's path; `--cache-ram 2048` hard-coded | Correct (server-context.cpp:4555-4582, :4633-4640, :1904-1914; live_run.py:238-239; frozen.json :39, :83; llama.cpp's own default is 8192, common.h:666). |
| opus-4 N7: no launch path sets `ONEAPI_DEVICE_SELECTOR`; dpct then builds a default-selector device | Correct (only opcheck-iq.sh sets it; helper.hpp:910-940). The time split is the paper's estimate. |
| opus-4 #3(b): persistent driver cache | This is the volume half of r1 item 9, accepted in r1 and never staffed (the paper says so). No ITERATIONS row shows it was tried. |
| opus-4 #4, opus-3 note: no CPU_REPACK on the live path | Correct and already acted on (ITERATIONS 19:40Z step 0; r3-repack re-scoped by the lead at 18:57Z). |
| research-1 #1 / research-2 #6 (multi-column XMX mat-vec #29864) | Already in the tree (`GGML_SYCL_XMX_MAX_COLS`, `GGML_SYCL_XMX_GLU_MAX_COLS`, ggml-sycl.cpp:130-131, :484-486). |
| research-1 #4 (chunked DeltaNet prefill) | The kernel is per-token (`//TODO: Add chunked kernel`, gated_delta_net.cpp:193). The op is 6.1-7.4 % of 27B prefill (prof-report). |
| research-1 #6 (`FA_ONEDNN_MAX_KV` ceiling) | Default 0 = unlimited (ggml-sycl.cpp:474). Nothing to raise. |
| research-2 #1 (sub-group 16) | Already 16 (`GGML_SYCL_WARP_SIZE=16`, CMakeLists.txt:241). |

## Accepted items, ranked by gain per effort and per GPU minute

### Wave 1: start now (code or flags first, GPU checks when the queue allows)

**1. Start-up env pack: Level Zero-only device init and a persistent driver cache (flags only)** - source: opus-4 #3; r1 item 9 (volume half)
- Goal: Flash-Next's first request costs 7.5-8.4 s more than later ones, and every server start spends 0.15-2.4 s before the
  first log line. Estimates: first request -6 to -7 s from the second start on (if the cost is kernel builds), every start
  -0.3 to -0.8 s. Every C1 arm and op test gets shorter too.
- Worker: **r1-coldstart** (it owns the start-up jobs) or autoengine; no new seat. No engine code.
- Files: `rust/ae-plan/src/planner.rs` (`base_config` env, `tensor_env`), `ae/planner.py` (parity), `tools/live_run.py`
  `build_run_argv`, `rust/ae-launch`, evals run scripts. (a) `ONEAPI_DEVICE_SELECTOR=level_zero:gpu`. (b) named volume
  `ae-kcache` at `/kcache` with `NEO_CACHE_PERSISTENT=1`, `NEO_CACHE_DIR=/kcache/neo`, `SYCL_CACHE_PERSISTENT=1`,
  `SYCL_CACHE_DIR=/kcache/sycl`, on our own containers only; clear the volume above 2 GB. opcheck keeps its cold setting.
- Tests: golden and parity tests for the env and the volume flag.
- GPU check: **one job, <= 20 min.** Six interleaved fresh starts of `llama-server --list-devices` per arm (unset vs selector).
  Then Flash-Next frozen config under C1: start with an empty volume, start with the volume kept, start with no volume;
  each records time to "model loaded" and request-1 TTFT on the 58-token prompt.
- Ship: (a) device lines byte-identical and median time to first log line lower by >= 0.2 s. (b) request 1 at the kept-volume
  start <= 0.4x of the no-volume start, greedy text identical across the three starts. If (b) misses, the cost is not kernel
  builds and the routed warm-up half of r1 item 9 is the remaining lever: report that.

**2. Flash-Next bit-identical across launches: oneDNN off (or deterministic) on top of bf16nc** - source: opus-3 #1
- Goal: no speed gain. If it passes, lossless Flash-Next changes are judged by identity (one ~15 min job) and not by two C1
  pairs against the A/A floor. That shortens the queue for items 6 and 9 here and for r1 item 8, r2 items 8-9, r3 item 7.
- Worker: **autoengine** (owner of bf16nc and of queued job 0904). No new seat.
- Change: arms added to 0904 or one follow-up job of the same shape: (a) `GGML_SYCL_BF16_NCOLS=1`; (b) (a) +
  `GGML_SYCL_ENABLE_DNN=0`; (c) (a) + `GGML_SYCL_DNN_DETERMINISTIC=1` (cherry-pick the gemm.hpp hunk from b50-prefetch into
  the bf16nc image; wiring only). Each arm logs which FLASH_ATTN_EXT kernel prefill takes, and (b) also runs with
  `GGML_SYCL_FA_ONEDNN=0` if oneDNN attention is still active there.
- Tests / GPU check: the same C1 job, interleaved a, b, c twice. Identity: the 24-prompt G2 set on two fresh launches per arm.
  Speed: @4K and short decode, prefill at 3.66K **and at 16K** (the papers' prefill bound was argued at 3.6K only).
- Ship: 24/24 bitwise-equal greedy text and top-10 logprobs across launches; decode within -1 % of (a) in both rounds; prefill
  within -3 % at both lengths; smoke >= 8. Then the env goes into Flash-Next's measured_best (Rust and Python parity) and
  `ae-quick` gets a Flash-Next identity gate. frozen.json stays the lead's.

**3. 27B long context: F16 K/V in the XMX decode attention kernel** - source: opus-1 #1 and opus-2 #1 (same idea, found independently)
- Goal: at 128K attention is 36.8 % of decode and runs at about half the card's byte rate. Estimate: decode +10-13 % @128K,
  +4-6 % @32K, about +1 % @4K. No VRAM cost. The largest decode lever in this round.
- Worker: **Opus high** (new kernel variant with the inline DPAS code). Worktree `autoengine-r4-fadpas`. **C++ scope.**
- **Step 0 before any kernel code** (no model, ~10 GPU min, rides on any queued 27B job): test-backend-ops perf of the existing
  DPAS kernel with q8_0 K/V at head size 256, 2 KV heads, 6 query heads per KV head, 1 and 3 query tokens, kv 4,096 / 32,768 /
  131,072, against TILE F16 on the same shapes (shape cases: cherry-pick the tests from r1-kv-once 4c7aed5). Go if q8_0 at
  3 tokens / 131,072 reaches >= 150 GB/s on its own bytes (143 MB in <= 0.95 ms). Stop below 120 GB/s and report.
- Files: `ggml/src/ggml-sycl/fattn-dpas.cpp` (`bool Q8` -> KV kind {q4_0, q8_0, f16}; Q staged as f16 tiles, Q.K by
  `fa_dpas_f16` with f32 accumulation; K/V rows copied as f16; split heuristic sized on f16 bytes;
  `ggml_sycl_flash_attn_ext_dpas_supported` accepts K = V = F16 when the switch is on, rows 16-byte aligned);
  `ggml-sycl.cpp:476` + `common.hpp:148` (switches `GGML_SYCL_FA_DPAS_F16`, default 0, and `GGML_SYCL_FA_DPAS_F16_MIN_KV`,
  default 2048); `fattn.cpp` (memory estimate for the split partials); `tests/test-backend-ops.cpp`.
- Tests: FLASH_ATTN_EXT with F16 K/V, switch 0 and 1, SYCL0 and SYCL1, all OK vs CPU: head size {128, 256}; KV heads
  {1, 2, 4}; ratio {1, 4, 6, 8}; query tokens {1, 2, 3, 4, 8, 31}; kv {256, 1,024, 4,096, 32,768, 131,072}; mask on; with and
  without sinks. Perf at kv 131,072: 3 tokens <= 0.65x of switch 0, 1 token <= 0.55x, else stop.
- GPU check: **one 27B job, <= 60 min**: the 0538 long-context ABAB (`agents/r1-kv-once-runs/b-long.py`, 3 needles @130K + 256
  tokens), a 32K probe, ae-speed @4K, G2 8 x 256 + smoke, MTP acceptance per arm at 4K and 128K.
- Ship (my proposal): >= +8 % @128K and >= +3 % @32K in both pairs; @4K not below -0.5 %; needle 3/3; acceptance within
  +-0.02 at both lengths; G2 pass; smoke >= 9. Not bit-identical by construction. **For the lead:** kv-once was dropped
  against +15 % @128K. If that bar still stands, say so before the worker starts; this kernel changes arithmetic, where
  kv-once only removed re-reads, so it has more room, but +15 % is at the top of the estimate.
- Flash-Next: no gain claimed. The worker reports from a load log whether its dense attention calls are F16 with a supported
  head size; a Flash-Next arm is a follow-up, not part of this item.

**4. Planner-owned prompt-cache and checkpoint budgets** - source: opus-4 #1(a), opus-2 #3
- Goal: every launch path forces `--cache-ram 2048`, so a 31K 27B chat (about 2.4 GiB) is never cached and returning to it
  re-prefills for 67.5 s; a file restore of the same state took about 1.9 s. Separately, a long chat keeps up to 32
  checkpoints (2.6-5.4 GB) that nothing budgets; on Flash-Next that anonymous growth evicts expert pages inside the 50g
  cgroup, and it makes the chat too large to cache at all.
- Worker: Opus medium. Worktree `autoengine-r4-plancache`. **Rust and Python only, no engine change.**
- Files: `rust/ae-plan/src/planner.rs` (`base_config`: `cache_ram_mib` per model, 27B 12288, Flash-Next 2048; `--ctx-checkpoints
  N` with N = clamp(`ckpt_ram_gb` / size, 2, 8), size from the GGUF recurrent-state rows plus the draft's partial state; both
  counted in `ram_budget`), `ae/planner.py`, `rules.json` (`ckpt_ram_gb` default 0.75), `tools/live_run.py` `build_run_argv`
  and `rust/ae-launch` (take both values from the plan).
- Tests: golden test with the real headers (Flash-Next 112.6 MiB per checkpoint gives N = 6; 27B emits 12288); parity suite;
  `live_run` argv test.
- GPU check: **none of its own.** The 27B part is measured by r3-spill's cache-check p4 case, which already has a RAM
  reference arm (A 31K -> B 3K -> A + 50): run that arm with the plan values. The Flash-Next part rides on item 8's
  live-shaped session (24-turn QA replay with `tools/multislot.py`, arm 32 checkpoints vs plan).
- Gate for making 12288 the 27B default: r3-statepath 1(a) passes (job 0710). Without it the 31K save costs about 16 s, and
  it lands on the next chat's first token.
- Ship: 27B p4 "A + 50" TTFT <= 0.1x with greedy text equal to a fresh prefill and MemAvailable >= 30 GB throughout.
  Flash-Next: RSS growth <= N x size + 10 %, `cachectl residency --class cpu_experts` at turn 24 within 1 % of turn 1, median
  decode of turns 13-24 not below the 32-checkpoint arm, edit and regenerate TTFT equal, no "exceeds cache size" line.
- For r3-spill: if this ships, the NVMe spill is needed for Flash-Next only (its RAM is the expert cache).

**5. One decode per short chat turn, and the cache save moved to idle time** - source: opus-4 #2, opus-4 #1(b)
- Goal: a short follow-up turn on the 27B costs about 337 ms before its first token whatever its length (6 to 35 tokens),
  because the prompt loop breaks at the user start and again 4 tokens before the end, and reads a checkpoint back before each
  part. Estimate: 27B ~320 -> 120-180 ms, Flash-Next ~600-760 -> 250-400 ms, on every short turn and tool round trip.
- Worker: **the r3-statepath worker** as its next parts (d) and (e): same lines as its `--ctx-checkpoint-tail`. Opus medium.
  **C++ scope**, two switches.
- **Step 0 first, no new job:** add 10 short QA-named follow-up turns at `-lv 4` to the queued job 0710, and record the 31K
  save time. Stop part (d) if the two extra decodes plus the readbacks are under 100 ms per turn.
- Files: `tools/server/server-context.cpp`:
  - (d) `release()` (:664) takes one `end_of_gen` checkpoint per slot for completion tasks on hybrid or recurrent models
    (`create_checkpoint` :2741 gets a tag). In the prompt loop (:4555-4582) and the pre-decode block (:4605-4640): when an
    `end_of_gen` checkpoint sits exactly at the cached end and the uncached span is <= T, do not break and do not checkpoint.
    Invalidate it on slot clear, on `memory_seq_rm`, and when the common prefix does not reach it. Flag
    `--ctx-checkpoint-merge-max T`, default 0.
  - (e) in the idle wait next to the `cache_idle_slots` block (:3096): after N ms idle, `prompt_save` for a released slot
    whose state is not cached yet. Flag `--cache-idle-save-ms N`, default 0.
  - `common/arg.cpp`, `common/common.h`; `rust/ae-plan/src/planner.rs` + `ae/planner.py`: T per model (Flash-Next <= 31 so
    the merged batch stays under the op-offload threshold of 32, and it follows that threshold if r1 1(a) moves it; 27B 64).
- Tests (test-server-component): 2-turn chat with a 12-token second turn gives 1 decode batch and 0 pre-decode checkpoints at
  switch on, 3 and 2 at switch off; spans above T identical to off; an edit of the last user message and a regenerate both
  restore `end_of_gen`; after a completion and N ms idle the cache holds the state and the next LRU pick logs "already in the
  cache".
- GPU check: **one job per model** (10 QA turns, reasoning on, 2 tool calls, switch 0 vs 1); the 27B one can share item 4's
  p4 run.
- Ship: median TTFT of turns with span <= T at <= 0.6x; turns above T within +-5 %; regenerate text byte-identical to the
  first answer at switch 1; G2 pass and smoke >= 9 (27B), A/A floor and smoke >= 8 (Flash-Next). Judged on G2, not identity:
  one batch where there were two gives different last-bit logits.
- Risk the worker must cover: with MTP on, the draft and speculative state at `release()` must be the state the next turn
  resumes from; test a regenerate with the head on.

**6. Flash-Next CPU experts: microbenchmark, then one grid decode per expert for the 2-7 rows that share it** - source: opus-3 #2 (step 0 also serves opus-3 #3)
- Goal: with the draft head on, a verify pass has 3 rows that touch about 22 experts per layer in about 30 (expert, row)
  pairs, and each pair decodes the weight block again. Estimate +3-8 % @4K, bit-identical; 0 with the head off.
- Worker: Opus medium. Worktree `autoengine-r4-cpumoe`. **C++ scope** (five new x86 kernels and a dispatch branch). r1 item 8
  (dynamic split) edits the same function: fix a merge order with its owner.
- **Step 0 before any kernel:** new `tests/test-moe-cpu-bench.cpp`: one Flash-Next layer as a CPU graph (gate, up, swiglu, down
  MUL_MAT_ID), synthetic weights of the real types and shapes, ids from the 0300 trace in `state/traces/`, `-t 16` with the
  frozen affinity. Arms: weights cold vs hot; 1 / 2 / 3 rows; a prototype multi-row dot for one type (IQ2_XXS) on vs off;
  predicted subset prefetched during a simulated 0.6 ms idle at 8 / 16 / 24 MiB (for item 9); report only: 4 KiB vs
  `MADV_HUGEPAGE` anonymous pages. CPU only, but run it as **one short evalq job** so the host is quiet and the load is
  recorded. Gate: 3-row time <= 0.85x at the real expert union, else stop and report.
- Files: `ggml/src/ggml-cpu/arch/x86/quants.c` (`ggml_vec_dot_<t>_q8_K_mr` for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, 2..4
  rows per call: decode once, one int32 sum and one float accumulator per row, same per-row float order as today);
  `ggml-cpu.c` (internal `vec_dot_mr` table; `_one_chunk` uses it when an expert has 2..7 rows; switch
  `GGML_CPU_MMID_MULTIROW`, default 0); `tests/test-backend-ops.cpp`.
- Tests: CPU MUL_MAT_ID, switch 0 vs 1 **bitwise equal** for the five types at 1..7 tokens with random and shared ids, at
  Flash-Next shapes (512 experts, 10 used, 2560 -> 512).
- GPU check: one Flash-Next job: identity switch 0 vs 1 with the head on (item 2's gate if it has shipped, else the
  37-47-token set from 0517), then one C1 pair @4K.
- Ship: bitwise tests pass; >= +3 % @4K in both rounds; short decode within +-2 %; smoke >= 8.

**7. No-model probe: can a copy and compute overlap on one card?** - source: opus-2 #2 stage 0, opus-1 #3 step 0, opus-1 #2 probe
- Goal: after the chunked exchange about 16 % of 27B prefill is still exchange time with the compute engine idle. Two builds
  want that time (item 10 and the held row-chunk item); both are worthless if a copy on a second queue or on the copy engine
  serialises with compute. One probe decides, in minutes, with no model.
- Worker: **r1-prefill-xchg** after its x2 verdict (it owns `xpipe.rs` and the probe), else Opus medium, worktree
  `autoengine-r4-overlap`.
- Files: `rust/b50-link/probe/devring_probe.cpp`, new sections. `sep-overlap`, per card: (i) a q5_K 8704x5120 `to_fp16` kernel
  alone; (ii) a 10.5 MB D2H + H2D pair on the SYCL queue; (iii) the same pair on b50-link's copy-engine `Ring`; (iv) the pair on
  a second in-order queue on ordinal 0; (v) (i) concurrent with (iii) and with (iv); (vi) a 1,024 x 5120 x 8704 GEMM concurrent
  with each. `sep-perdir`: `sep_legacy` with the per-direction order at 20 / 61 / 245 KB.
- GPU check: **one short job, no model** (<= 10 min), any time.
- Result rules: item 10 may start only if (v) <= 1.15x max(i, iii) and (iii) <= 1.1x (ii). The row-chunk item stays held unless
  (vi) slows the GEMM by <= 10 % with the copy finishing inside it. Per-direction exchange stays rejected unless `sep-perdir`
  is <= 0.85x of `sep_legacy` at 61 KB.

**8. Residency keeper for live Flash-Next sessions (Rust)** - source: opus-3 #4
- Goal: nothing restores CPU-expert pages that leave the page cache during a session (builds, other models, sync). Decode then
  runs at 13-15 t/s @4K and not at the warm ~18.5 until the pages fault back in one by one. No effect on C1 benchmarks.
- Worker: Opus medium (well specified; Sonnet medium if the lead prefers). Worktree `autoengine-r4-keeper`. Rust only.
- Files: `rust/cachectl` new `keep` subcommand (`--class cpu_experts --rank <tsv> --interval 20 --max-mbps 300 --min-avail-gb 24
  --stop-on-memevents high`): mincore per expert range in rank order; re-read missing pages at idle I/O priority and under the
  rate cap, only while MemAvailable is above the floor and the container memcg's `memory.events` high / max counters are not
  rising; back off 5 min when either trips; never the PLE table; never locks. `tools/live_run.py` / `ae-launch` start it
  **inside the Flash-Next container** for live sessions only (page cache is charged to the reader's memcg), off for C1 jobs.
- Tests: Rust unit tests (rank order, rate cap, back-off on a synthetic `memory.events` change, PLE ranges excluded). Host-only:
  in a throwaway container of ours with the same memory cap, drop 25 % of the ranges; residency back to >= 0.98 within two
  intervals with keep on, unchanged with keep off.
- GPU check: one live-shaped Flash-Next job (QA prompts), shared with item 4's 24-turn replay: @4K probe, drop 25 % of
  cpu_experts, probe at once and after 60 s, keep off vs on.
- Ship: with keep on the 60 s probe is within 3 % of the first and window faults are <= 0.2x of keep off; MemAvailable never
  below the floor because of the keeper.

### Wave 2: start when the named gate is met

**9. Idle-window prefetch of the next layer's predicted experts into L2/L3** - source: opus-3 #3. Gate: item 6's step 0 shows the 3-row layer pass >= 1.3x faster with the prefetch arm than cold, and item 6 and r1 item 8 have their verdicts.
- Same worker and worktree as item 6. **C++ scope.** `ggml-cpu.c` (job walked by spinning workers in
  `ggml_graph_compute_poll_for_work` in 4 KiB steps, checking for work between steps; post from `mul_mat_id` on a CPU
  `ffn_down_exps`; predicted experts visited first), `ggml-cpu.h`, `src/llama-model.cpp` (register the CPU layers),
  `rust/expert-predict` linked as on b50-prefetch. Switch `GGML_CPU_MOE_PREFETCH_MIB`, default 0; stats line.
- Ship: bitwise equal at switch 0 vs 1, also with a deliberately wrong prediction; >= +4 % @4K in both rounds; no new major
  faults; Kev :11435 and Laya :18040 latency within +10 % under a read-only one-request-per-second probe (the prefetch takes
  DRAM bandwidth from them, so this gate is not optional).

**10. 27B prefill: exchange copies on the copy engine, next segment's weights dequantised meanwhile** - source: opus-2 #2 stages 1-2. Gate: r1-prefill-xchg merged and item 7's rule for it met.
- Worker: the r1-prefill-xchg worker or Opus high. Worktree `autoengine-r4-predq`. **C++ scope**, stale-data class.
- Rust: `rust/b50-link/src/xpipe.rs` (chunk loop on the copy-engine ring for messages >= 1 MiB; the pre-dequant pick with a
  300 MiB per-card budget, in graph order). C++ wiring: the large-message branch of the SYCL allreduce (ggml-sycl.cpp
  ~:8484-8520), `ggml_backend_meta_graph_compute` (optional proc `ggml_backend_comm_predequant`, looked up like the
  allreduce), `ggml_sycl_op_mul_mat_sycl` (:3383: use the pre-dequantised buffer when present; clear the table at graph end).
  Switches `GGML_SYCL_XCHG_BCS`, `GGML_SYCL_PREDQ`, default 0.
- Ship: `GGML_SYCL_XCHG_VERIFY=1` clean at 4K and 32K; greedy 3 x 512 byte-identical; prefill >= +5 % @4K in both pairs; 128K
  prefill not lower; decode within +-1 %. Estimate +5-9 % @4K.

**11. Long prompts: take the near-end checkpoint from the recurrent snapshot slots, off the TTFT path** - source: opus-2 #4. Gate: job 0710's log shows the 4-token tail pass plus its checkpoint copy >= 150 ms, and item 5 is merged (same lines).
- Same worker as item 5. **C++ scope**, medium risk (pending-checkpoint lifetime). `common/common.cpp:1749` (`n_rs_seq` =
  max(draft need, checkpoint offset) when on), `src/llama-memory-recurrent.cpp` + `include/llama.h` + `src/llama-context.cpp`
  (partial state from a given snapshot slot), `tools/server/server-context.cpp` (:4555-4583, :2741-2810). Flag
  `--ctx-checkpoint-rs`, default off. The planner adds the two extra slots to the VRAM fit and leaves the flag off where they
  do not fit: Flash-Next at 128K has 1.0 GiB on GPU1 today.
- Ship: TTFT of prompts above T at -0.15 s or better in both arms; restore cases unchanged; checkpoint bytes equal to today's
  split path on a CPU test model; smoke 27B >= 9, Flash-Next >= 8.

**12. Held items whose gates the 0533 profile now meets** - source: opus-2 "held items"
- r2 opus-2 #4 (implicit causal mask in the oneDNN prefill attention): its gate was "attention + input upload >= 15 % of the
  128K ubatch"; attention alone is 21.7 %. Next step is the no-model oneDNN probe at the 27B shape (explicit vs implicit
  causal mask), which can share item 7's slot. Build only if the probe shows >= 1.2x on that call.
- r2 item 10 (windowed attention for the MTP draft head): gate met (kv-once has its verdict), but run it after item 3, which
  changes what those calls cost.
- r3 item 12 (oneDNN compile ahead): still waits for the compile log from job 0710.

## Rejected or held (one line each)

- opus-1 #2 (per-direction exchange) as a build: rejected, each card has one in-order queue, so GPU1's upload still waits behind its own slow D2H; the saving is a memcpy, not a link crossing. Its probe section rides in item 7.
- opus-1 #3 (row-chunked FFN segments around the allreduce): held behind item 7 and item 10; L effort, high risk, reads the FFN weights twice, and item 10 targets the same idle time with byte-identical output.
- opus-2 #1 stage 3 (lift the DPAS row cap to ~128 as a TTFT fallback): held until item 3 ships and r3 item 12's compile log exists.
- opus-2 #2 stage 3 (two-micro-batch overlap): held, same idea as opus-1 #3.
- opus-3 #1 as "free": accepted as item 2 with one correction, `ENABLE_DNN=0` does not switch off the oneDNN attention, so the job must check the attention kernel and long-prompt prefill.
- opus-4 #3(b) as a new idea: not new, it is r1 item 9's volume; accepted as item 1 because r1 item 9 was never staffed.
- opus-4 #4, r3 item 11 (concurrent draft load): **drop**, its gate (draft >= 1.5 s) cannot pass, the whole post-load tail is 0.87-0.93 s with hygiene on.
- opus-4 #4, r3 item 10 (planner read order): shrink to the "loader context order changed" test inside r2-preload; `cpu_repacked` is empty on the live path.
- research-1 #1, research-2 #6 (multi-column XMX mat-vec #29864): rejected, already in the tree; extending it to IQ types is backlog P15, and the fused IQ4_XS gate/up measured +1.9 %.
- research-1 #2 (run cache misses on the CPU, #30966 / #31853): rejected, the live Flash-Next config uses `--n-cpu-moe`, not the expert cache; no diff was read.
- research-1 #3 (routing prediction from hidden state): rejected, duplicate of the closed nextmix and predictor work (< 1 % as an SSD prefetch); the DRAM-to-cache variant is item 9.
- research-1 #4, #5 (chunked DeltaNet prefill, multiplication-only inverse): rejected again (r1 opus-2 #5), the op is 6-7 % of 27B prefill, a medium-hard new kernel for at most ~2 %; #5 is lossy.
- research-1 #6 (raise the oneDNN attention KV ceiling): closed, the ceiling is 0 = unlimited.
- research-1 #7, #8 (n-gram drafting, ik interleaved quants): no new content; plan S3.1 / S3.2 and r3 exclusions stand.
- research-2 #1 (sub-group 16): closed, the fork already builds with 16.
- research-2 #2 (compute-runtime 26.40): no new work item; when DRIVER-RESEARCH row 8's image is built, run item 7's probe and one prefill A/B on it.
- research-2 #3 (toolchain flag audit): closed, the images are built ahead of time for bmg_g21; the runtime-built library kernels are item 1(b).
- research-2 #4 (Level Zero cache reservation): rejected, no evidence the extension exists on Xe2, and the gain is unargued.
- research-2 #5 (SLPC profile): closed in r3 (both cards `base`, 2600 MHz).

## Notes for running items (no new work)

- **r3-statepath (job 0710):** add the 10 short follow-up turns at `-lv 4` and record the 31K save time. That one log gates
  items 4, 5 and 11 with no extra GPU minutes.
- **r3-spill:** its p4 RAM reference arm doubles as item 4's 27B measurement. If item 4 ships, narrow the spill to Flash-Next.
- **bf16nc (0904):** its ship rule (>= +2 % in both pairs) should also accept "identity with oneDNN off at equal speed"
  (item 2), which is worth more than the 2 %.
- **r1 item 8 (dynamic CPU split):** it breaks the worker-to-slice mapping that item 9 uses for L2; if it ships, item 9
  targets L3 and posts per-expert ranges.
- **MTP n = 3 on the 27B:** the 041a loss (-5 %) was measured before the IQ4 column fix and the reorder made extra rows cheap.
  The planned S1.5 / P2 sweep should be re-run on the reorder default (opus-1's note; no new item).

## Suggested seats

New Opus seats: item 3 (**high**), items 4, 6 and 8 (medium). Existing workers: item 1 r1-coldstart, item 2 autoengine,
item 5 r3-statepath, item 7 r1-prefill-xchg. Items 3, 5 and 6 are C++ scope and need the lead's OK; item 3 also needs the
lead's word on the 128K bar. New GPU jobs in wave 1: item 1 (<= 20 min), item 3 (<= 60 min, step 0 rides along), item 6 (step 0
short CPU job, then one Flash-Next job), item 7 (<= 10 min, no model); items 2, 4, 5 and 8 ride on 0904, r3-spill's p4 and one
shared Flash-Next live-shaped session, plus one 27B and one Flash-Next turn job for item 5. By gain per GPU minute: items 1, 7
and 2 first, then item 3's step 0, then 3, 6, 5. Every merge: tests, GPU check, quality gate, then a merge commit to master.
