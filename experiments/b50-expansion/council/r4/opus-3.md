# Council r4, member 3 (Opus): MoE / Flash-Next (CPU experts, RAM cache, expert placement, prefetch, determinism)

Read-only round. I ran nothing on the GPUs, started no containers and queued no jobs. Host reads only: `lscpu`, `/proc/cpuinfo`
flags, the THP sysfs mode.

Sources:
- autoengine master 3ab8509 (`engine/llama`, `rust/`), plus bf16nc commit 438db1e;
- council r1-r3 papers and VERIFIED-PLANs, ITERATIONS.md to 19:40Z, BACKLOG-ENGINE.md, the LIVE-TEST-RUNBOOK claim sheet;
- b50-lead STATUS (last 60 lines), b50-prefetch STATUS and its research/FLASHNEXT-NONDETERMINISM.md and SSD-TIER-C1-UNSTABLE.md
  (autoengine-prefetch worktree);
- b50-opus-s0 notes, the G0 verdict and the 0504 VTune summary;
- r3-repack and r3-mmidq2 STATUS; SIZING-FLASHNEXT.md; INTEGRATION-PLAN.md S0-S5.

Labels: [M] measured in an existing log, [C] code read, [D] arithmetic from [M]/[C], [E] my estimate.

Not repeated here (planned, staffed, measured or rejected):
- r1 1-14: offload cutoff, threads/affinity sweep, `-ub 4096`, the dynamic CPU MUL_MAT_ID split (r1 item 8), pinned and overlapped
  prefill upload (r1 item 10), the determinism bisect;
- r2 1-15: alias merge, hygiene, top-k mask, shared-expert hoist, MoE reduce + async host copies, PLE cool;
- r3 1-14: Q2_0 grouped GEMM, the small-batch GPU MMVQ, the layout cells, the P10 pin retest, the IQ4_NL MoE reorder, and THP
  for the file mapping (r3 item 13, never on CPU experts);
- S0.4 lock / G0, S1.1-S1.8, S5.1-S5.4;
- next-layer prefetch from SSD (< 1 %), and the IQK/R4 CPU kernels.

Host facts used below [M, lscpu]:
- CPU: Ultra 9 285HX, 24 cores (8 P + 16 E), AVX2 + AVX-VNNI, no AVX-512.
- Cache: **L2 40 MiB total** (3 MiB per P-core, 4 MiB per 4-core E cluster), **L3 36 MiB**.
- THP mode: `madvise`.
- Flash-Next live flags: `-t 16`, default `--poll 50`, ncm 42, `-ts 26,22`, MTP n=2 (frozen.json).

| # | Idea | Phase | Expected gain | Effort | Output |
|---|---|---|---|---|---|
| 1 | Bit-identical Flash-Next for free: run `GGML_SYCL_ENABLE_DNN=0` (or deterministic oneDNN) **on top of bf16nc** | all FN gates | 0 % speed; FN identity gates replace A/A-floor ABABs, so the GPU queue is relieved | XS (env arms) / S | bit-identical across launches |
| 2 | Multi-row CPU expert dot: decode each weight block once for the 2-7 rows routed to one expert | FN decode head on (verify rows), CPU prefill < 32 tokens | +3-8 % @4K [E], gated by step 0 | S-M | bit-identical |
| 3 | Idle-window prefetch: the spinning CPU workers pull the next layer's predicted experts into their L2/L3 while the GPU runs | FN decode | 0 to +10 % @4K [E], gated by step 0 | M | bit-identical (cache hints only) |
| 4 | Residency keeper: re-read evicted CPU-expert pages in the background during a live session (a soft lock) | FN live sessions, first token after idle | 0 on C1 benchmarks; keeps live decode at the warm level (18.5 vs 13-15 t/s @4K when evicted [M]) | S (Rust) | none |

Step 0 (shared by ideas 2 and 3, and it settles a TLB question for S5.1): one CPU-only microbenchmark, see idea 2.

---

## 1. Bit-identical Flash-Next for free: DNN off (or deterministic) on top of bf16nc

**Evidence**
- [M] b50-prefetch E1 (0529b): with oneDNN on, only 2 of 8 G2 prompts are bit-identical across launches, and inside one server
  too. With `GGML_SYCL_ENABLE_DNN=0`: 8/8 in both cases. Prefill showed no visible cost at 3.6K (noisy job). The STATUS
  (18:54Z) says DNN=0 "costs 15 % decode, so it is not shipped".
- [C] Why decode pays 15 %: on the head-on config every verify pass has 3 rows, so every BF16 weight with `src1_ncols > 1`
  goes to `ggml_sycl_op_mul_mat_sycl`.
  - With DNN on it takes the oneDNN BF16 fast path (ggml-sycl.cpp:3325-3345).
  - With DNN=0 it is neither quantised nor F16, so it falls to the F32 branch (:3415-3450). That branch converts the
    **whole BF16 weight to f32 on every call** and then runs a oneMKL sgemm.
  - Flash-Next reads 1.38 GiB of BF16 weights per pass (ITERATIONS 01:42Z: hc_*, routers, indexer, ssm_alpha/beta). So
    DNN=0 adds about 2.8 GB of f32 writes plus their reads per pass [D]: about 20-25 ms at ~220 GB/s on a ~106 ms pass.
    That matches the 15 %.
- [C] bf16nc (438db1e, `GGML_SYCL_BF16_NCOLS=1`) sends BF16 with 2..8 columns to the DMMV multi-column kernel **before**
  `op_mul_mat_sycl` (`ggml_sycl_bf16_ncols_ok`, and the `src1->ne[1] > 1` routing to the DMMV op). So with bf16nc on, decode
  verify rows never reach the oneDNN or F32 branches, and DNN=0 should cost about 0 in decode.
- [C] What is left on oneDNN with bf16nc on is prefill only:
  - quantised dense mat-muls with > 64 columns (:3396; with DNN=0 they take the same f16 conversion, then oneMKL hgemm);
  - F32 GEMMs >= 256³ (:3440);
  - BF16 with > 8 columns. These go to the F32 branch with DNN=0. That is ~1.5 TFLOP of FP32 per 1024-token ubatch, about
    0.15 s of a ~4.45 s ubatch [D], so <= -3 % prefill.
- [M] E1 also showed that decode itself was already deterministic: identical prompts stay identical for 256 MTP steps. The
  noise enters in prefill, which is exactly the remaining oneDNN set.

**Change** (no new logic; arms in the job that is already queued)
- bf16nc's C1 ABAB is queued as 0904 (`BF16_NCOLS` 0 vs 1). Add two arms to it, or one follow-up job of the same shape:
  - (b) `GGML_SYCL_BF16_NCOLS=1 GGML_SYCL_ENABLE_DNN=0`;
  - (c) `GGML_SYCL_BF16_NCOLS=1` plus b50-prefetch's `GGML_SYCL_DNN_DETERMINISTIC=1` (wired on branch b50-prefetch, never
    compiled: `dnnl::primitive_attr::set_deterministic(true)` next to the scratchpad attr in `gemm.hpp:57-66`).
  - (c) keeps oneDNN's XMX prefill and fixes only its reduction order. Build it into the bf16nc image.
- If (b) or (c) passes: put that env into ae-llama's Flash-Next measured_best env (rules.json, Rust and Python parity). Also
  add a **Flash-Next identity gate** to `ae-quick` / the quality gate: greedy text and G2 top-10 logprobs bitwise equal to
  the base, used for lossless changes.
  - Keep the A/A floor (top-1 0.989, KL 0.0008) only for items that change numerics.
- frozen.json stays the lead's.

**Expected**
- Speed: decode @4K within +-1 % of arm (a); prefill 0 to -3 % for (b), about 0 for (c).
- The real gain is queue time. Today a lossless Flash-Next item needs two C1 pairs judged against a 0.989 floor that hides
  small errors. With identity, one ~10-15 min identity job proves losslessness, and one C1 pair measures speed.
- The items that become identity-gated:
  - this paper's items 2 and 3;
  - r1 item 8 (dynamic split), r2 items 8 (hoist) and 9 (MoE reduce);
  - r3 item 7 (small-batch MMVQ), if its kernel sums in the same order.

**Effort** XS for (b) (env only), S for (c) (compile the wired switch). **Risk** low.
- If (c) is not deterministic on this oneDNN build, (b) is the answer.
- (b)'s prefill cost is bounded above, and it is measured in the same job.

**Test**
1. Same C1 job, interleaved: a, b, c, a, b, c.
2. Identity: the 24-prompt G2 set on two fresh launches per arm. (b) and (c) must give 24/24 bitwise-equal greedy text and
   top-10 logprobs; (a) is expected at about 6/24.
3. Speed: @4K and short decode within -1 % of (a) in both rounds; prefill (3.66K) within -3 %; acceptance within +-0.02;
   smoke >= 8.
4. Ship (b) or (c), whichever is faster at prefill among those that pass step 2.

## 2. Multi-row CPU expert dot: decode each weight block once for the 2-7 rows of one expert

**Evidence**
- [C] Decode-time CPU experts run `ggml_compute_forward_mul_mat_id` (ggml-cpu.c:1566). Rows are grouped by expert
  (`matrix_rows`), but `_one_chunk` (:1495-1555) calls `vec_dot(..., nrc = 1)` once per (weight row, activation row) pair.
  - So an expert used by 3 verify rows is **decoded 3 times**.
  - The tiled multi-row path takes over only at >= 8 rows per expert (`ggml_tiled_min_batch`, tiled.cpp:1202). Below that
    every x86 IQ kernel asserts `nrc == 1`. The x86 traits all have `.nrows = 1`; the `nrows = 2` entries are ARM mmla.
- [C] For the grid types (gate/up are IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S), the weight side is most of the work.
  Per 64 values, `ggml_vec_dot_iq2_xxs_q8_K` (arch/x86/quants.c:2856) does:
  - on the weight side: a 16-byte memcpy, 8 grid-table loads, 8 sign-table loads, 4 `_mm256_set_epi64x` (each ~5 uops) and
    the shifts;
  - on the activation side: 2 loads, 2 `sign_epi8`, 2 `maddubs`, 2 `madd`, 2 adds.
  - [D] That is roughly 75-80 % weight side.
- [M] ITERATIONS 19:35Z: a 3-row verify touches ~22 experts per layer against 10 for one row (overlap 0.37). That is about
  30 (expert, row) pairs on 22 unique experts.
  - [D] Decoding once per expert gives a compute ratio of (0.78 x 22 + 0.22 x 30) / 30 ≈ **0.79**: -21 % CPU-expert compute
    per verify pass.
  - Experts used by all 3 rows drop to ~0.47.
- [D] The verify pass is ~106 ms (18.5 t/s @4K at ~1.96 tokens per pass). Its CPU-expert part reads ~1.5 GB (22 x 1.67 MiB x 42
  layers). The share of that part that is compute-bound rather than DRAM-bound is unknown. With 8 P + 8 E threads on static
  slices, the E-cores at roughly half P speed on grid decode [E] probably make it compute- or imbalance-bound. Step 0 measures
  it.

**Change** (switch `GGML_CPU_MMID_MULTIROW=1`, default 0)
- `ggml/src/ggml-cpu/arch/x86/quants.c`: add `ggml_vec_dot_<t>_q8_K_mr(n, s[], vx, vy[], nr)` for IQ2_XXS, IQ2_XS, IQ2_S,
  IQ3_XXS and IQ3_S (nr 2..7). Q2_0 and IQ4_NL (the downs) come later and only if step 0 shows a gain: their decode is cheap.
  - Decode the grid and signs of each 64-value step once, then for each row: `sign_epi8`, `maddubs`, `madd` into **one
    int32 accumulator per row**.
  - Integer sums are exact, so merging today's `sumi1`/`sumi2` into one register changes nothing.
  - Keep the per-row float order: one `fmadd(d_row, cvt(sumi), accumf_row)` per 256-block, then the same `hsum_float_8`
    and `0.125f` scale. Every row's result is then bitwise equal to today's `nrc = 1` call.
  - Register budget on AVX2 (16 ymm): 2 per row (int sum, float accum) + ~6 shared. Process up to 4 rows per call and
    loop for 5-7.
- `ggml-cpu.c`: an internal table `vec_dot_mr[GGML_TYPE_COUNT]`, kept out of the public traits struct.
  - In `_one_chunk`, when `ir1_end - ir1_start` is 2..7 and the type has an mr kernel, loop weight rows outer and call
    `vec_dot_mr` with that expert's rows' src1 pointers. Everything else is unchanged (the tiled path at >= 8 rows, single
    rows).
- `tests/test-backend-ops.cpp`: CPU MUL_MAT_ID cases with forced shared experts (ids repeated across n = 2..7 tokens), the
  five types, Flash-Next shapes (n_as 512, n_used 10, 2560 -> 512).
- Same function as r1 item 8 (dynamic split): one worker or a fixed merge order. The two compose: item 8 balances the
  slices, this item shrinks them.

**Step 0** (shared with idea 3; CPU only, no model, one short evalq slot so host load is recorded)
- New `tests/test-moe-cpu-bench.cpp`: a real `ggml` CPU graph with one Flash-Next layer (gate, up, swiglu, down MUL_MAT_ID).
  - Weights are synthetic buffers of the real types and shapes (Q2_0 down on 29 of the 42 CPU layers, IQ4_NL on 13).
  - Ids come from the 0300 trace rows in `state/traces/`, so the 1-row and 3-row unions are real.
  - Run with `-t 16` and the frozen affinity.
- Report µs per layer for these arms:
  - (i) weights cold: flush with a 256 MiB read;
  - (ii) weights hot (repeat);
  - (iii) multi-row on vs off at 1 / 2 / 3 rows;
  - (iv) for idea 3: the predicted subset prefetched by 15 threads during a simulated 0.6 ms idle, budgets 8 / 16 / 24 MiB,
    `_MM_HINT_T1` vs `T2`;
  - (v) report only: the same weights in 4 KiB vs `MADV_HUGEPAGE` anonymous pages.
- What the arms tell: (i) vs (ii) says DRAM-bound or not; (iii) says whether decode is the cost; (v) says whether the
  CPU-expert path is TLB-bound. Arm (v) feeds S5.1's locked-RAM tier only; this paper proposes no THP change.
- Gate for idea 2: (iii) 3-row time <= 0.85x at the real union. Else stop.

**Expected**
- +3-8 % @4K with the head on [E]: CPU experts are ~35-45 % of the pass, -21 % of their compute, and some of that time is
  DRAM. Short decode moves less.
- Also helps CPU prefill of prompts under 32 tokens (2-7 rows per expert there) and any `-np 2` decode.
- 0 with the head off.

**Effort** S-M (~250 lines: five kernels, dispatch, tests). **Risk** low.
- Output is bitwise equal by construction, and the tests check it.
- Performance risk: register spills at 4 rows. The bench decides between nr <= 3 and nr <= 4.

**Test**
1. test-backend-ops CPU MUL_MAT_ID: switch 0 vs 1 **bitwise equal** for all five types at n = 1..7, with random and shared
   ids.
2. Step 0 gate as above.
3. Flash-Next: identity (idea 1's gate, or until then the 37-47-token prompt set from 0517) switch 0 vs 1, head on.
4. One C1 pair @4K: >= +3 % in both rounds, short within +-2 %. If idea 1 is in, one pair plus identity is enough.

## 3. Idle-window prefetch: spinning workers pull the next layer's predicted experts into L2/L3

**Evidence**
- [C] Between two CPU-expert splits the GPU runs the rest of the layer: combine, shared expert, the next layer's attention,
  the router. During that time the 15 CPU workers spin.
  - `ggml_graph_compute_poll_for_work` (ggml-cpu.c:3233) spins `1024 * 128 * poll` rounds of `cpu_relax`. With the default
    `--poll 50` that is far longer than one GPU window.
  - **So the cores are already burning cycles and doing nothing.**
- [D] The window is ~0.45-0.95 ms per layer. 0504 shows ~1.5 s of GPU kernel time over 33-64 decode tokens on 48 layers; the
  two papers disagree on the token count, and the stats below measure it.
  - At the measured 60.7 GB/s host DRAM (WORK-SPLITS.md), 0.45 ms moves ~27 MB: about 16 experts.
- [M] EXPERT-PREDICTOR.md and the merged `rust/expert-predict` (bfd596e): held-out recall of layer l+1's experts from layer l's
  ids ("mix") is 0.48 at M = 16 and 0.63 at M = 32. The C ABI `aep_predict(h, layer, ids, n, out, m)` exists.
  - It was dropped because it saves < 1 % **as an SSD prefetch**: the live config reads nothing from the SSD once warm.
    This idea moves weights DRAM -> cache, a different target, and nobody has measured it.
- [C] With today's static slices (`nchunk0 = nth` whenever chunks < 4 x nth, ggml-cpu.c:1720-1723), worker `ith` always
  computes row slice `ith` of every expert. So each worker can prefetch **its own slice into its own L2**:
  - 16 experts x 1.67 MiB / 16 threads ≈ 1.7 MiB per worker, which fits a P-core's 3 MiB L2;
  - the E-cores share 4 MiB per 4-core cluster, so part of theirs spills to L3.
  - L2 + L3 = 76 MiB here.
  - Under r1 item 8's dynamic split the mapping is lost, and the target becomes L3 (`_MM_HINT_T2`).
- [C] Software prefetch to a non-resident page is dropped, not faulted. So a wrong or evicted prediction costs DRAM
  bandwidth only, never a major fault inside a worker.

**Change** (switch `GGML_CPU_MOE_PREFETCH_MIB=<budget>`, default 0)
- `ggml/include/ggml-cpu.h` + `ggml-cpu.c`: two small entry points.
  - `ggml_cpu_moe_register(layer, gate, nb02_g, up, nb02_u, down, nb02_d, nth_slices)`: called at load.
  - `ggml_cpu_moe_post(layer_next, const int32_t * experts, int n)`: posts a job.
- A posted job holds (address, length) ranges split per worker by today's static slice rule.
- In `ggml_graph_compute_poll_for_work`, a spinning worker with a pending job walks its ranges in 4 KiB steps with
  `_mm_prefetch` and checks `ggml_graph_compute_thread_ready` between steps, so new work always wins.
- Worker 0 (the main thread, which submits the GPU work) never prefetches.
- In `ggml_compute_forward_mul_mat_id`, for a CPU `blk.N.ffn_down_exps` with the switch on, thread 0 after the grouping:
  - takes the union of this pass's layer-N ids over the rows (1-3);
  - calls `aep_predict` per row for layer N+1 and unions the results, up to the budget;
  - posts the job. It runs after this CPU split returns, during the GPU window.
- In the next layer's gate/up/down ops, visit the predicted experts first: reorder the `cur_a` loop so the posted set comes
  first, then the rest.
  - That is bit-identical: each expert writes its own `dst` rows.
  - It keeps prefetched lines from being evicted by the unpredicted experts' streaming before they are used.
- `src/llama-model.cpp`: after load, register each CPU-buffer layer's `ffn_{gate,up,down}_exps` (behind the switch).
- Link `rust/expert-predict` as the SSD-sink branch did (b50-prefetch); table from the 0300 trace via `AE_MOE_PREDICT_TABLE`.
- Stats (`GGML_CPU_MOE_STATS=1`, one line every 64 passes):
  - median GPU-window µs (measured in the poll loop);
  - bytes prefetched and prefetches aborted;
  - the share of the next layer's actual expert bytes that were in the posted set.
- Stage 2, only if stage 1 passes and the coverage stat is the limit: a better predictor from the GPU, either nextmix
  (b50-cache: rank-0 94 %) or the next router on the current residual. That needs graph wiring, so it gets its own gate.

**Expected** [E]
- If step 0 shows the 3-row layer pass is DRAM-bound and arm (iv) recovers >= 30 % at 16 MiB: about 40-55 % of the next
  layer's expert bytes come from cache. That is -10 to -20 ms per ~106 ms pass, **up to +10 % @4K**, for no extra CPU
  time, since the workers spin anyway.
- If the pass is compute-bound: ~0. Idea 2 plus r1 item 8 then shift the balance, and this item is re-checked after them.
- Cost to neighbours: about 0.6-0.9 GB per pass of extra DRAM reads, half of it wasted on wrong predictions (~5-8 GB/s).
  Kev, Laya and the embeddings service share DRAM and L3.

**Effort** M (~300 lines of C++ and the Rust link). **Risk**
- Output: none. Prefetch is a hint, and the visit reorder is per-expert independent.
- Performance: DRAM traffic taken from the production services, and wasted prefetch. The budget is capped and the stats
  show it.
- Complexity sits in the poll loop: keep the check-for-work cadence at 4 KiB.

**Test**
1. Step 0 arm (iv): >= 1.3x faster 3-row layer pass at the best budget than cold, else stop.
2. test-backend-ops CPU MUL_MAT_ID switch 0 vs 1 bitwise equal. Also a unit test in which the posted set is wrong (random),
   which must still give equal output.
3. One Flash-Next job with stats on (any queued Flash-Next job can carry it):
   - median GPU window >= 0.4 ms;
   - coverage >= 0.4;
   - no new major faults;
   - Kev :11435 and Laya :18040 latency under a read-only probe of one request per second, against the same probe with the
     switch off, within +10 %.
4. Identity (idea 1's gate, or the 37-47-token set) switch 0 vs 1, then one C1 pair @4K >= +4 % in both rounds.

## 4. Residency keeper: re-read evicted CPU-expert pages during a live session

**Evidence**
- [M] Page-cache state swings Flash-Next decode by up to ~35 % @4K (045a/045c/045e: 14.3 vs 17.7 vs 19.3). The claim sheet's
  honest number is "~18.5 when warm", with stock parity cold (13.5).
- [M] 0566 pair 2: Flash-Next cpu_experts residency was 0.734 after a 27B run, even with hygiene. Cached memory fell 9.7 GB
  during that run from a cause outside it. 0522 and dn1: every live-config run was CACHE-UNSTABLE before hygiene.
- [M] G0 verdict (Fable): "prewarm without lock does nothing against mid-run eviction". The lock itself is held back by the
  18 GB rule (budget = MemAvailable - 22 GB) and by G0's design questions.
- [C] `rust/cachectl` already has per-class mincore residency, ranked prewarm and drop (S0.1).
- Nothing today restores pages that leave **during** a session: builds, docker pulls, Nextcloud sync, the 27B's leftovers.
  The next request after that pays faults inside the CPU mat-mul.

**Change** (Rust only, opt-in)
- `rust/cachectl`: a new `keep` subcommand.
  - `cachectl keep --class cpu_experts --rank state/hotx/flashnext-0300-hot.tsv --interval 20 --max-mbps 300
    --min-avail-gb 24 --stop-on-memevents high`.
  - Every interval: mincore per expert range in rank order. Re-read missing pages (pread, `ionice -c3`, rate-capped) only
    while MemAvailable is above the floor, and only while the container memcg's `memory.events` `high` / `max` counters
    are not rising. Back off for 5 min when either trips.
  - It never touches the PLE table (li73), and never locks.
- It must run **inside the Flash-Next container**, for example a second process started by the launch wrapper. Page cache is
  charged to the reader's memcg: run from the host, the pages would land in dev.slice (9-11 GiB cap) and thrash, not in the
  container's 50g.
- `tools/live_run.py` / `ae-launch`: start it for live sessions only. Off for C1 ABABs: C1 controls residency itself, and the
  keeper would be a second variable.

**Expected**
- Benchmarks: 0. Live: decode after an outside eviction comes back to the warm ~18.5 t/s @4K within one interval, instead of
  paying 13-15 t/s until the pages fault back in.
- First token after idle: no fault burst.
- Cost: a few hundred MB/s of low-priority reads, only when RAM is free.

**Effort** S (~150 lines of Rust + launch wiring + tests). **Risk** fighting real memory pressure. The two guards (MemAvailable
floor, memcg events) and the back-off address it, and the keeper never holds pages: the kernel can still take them.

**Test**
1. Rust unit tests: rank order, rate cap, back-off on a synthetic `memory.events` change, PLE ranges excluded.
2. Host-only (no GPU): on a prewarmed mapping of the GGUF inside a throwaway container with the same memcg cap, run
   `cachectl drop --class cpu_experts` on 25 % of the ranges. Residency must climb back to >= 0.98 within 2 intervals with
   keep on, and stay put with keep off.
3. One live-shaped Flash-Next job (QA prompts):
   - @4K probe;
   - drop 25 % of cpu_experts as above;
   - @4K probe right away, and again after 60 s;
   - keep off vs on.
   - With keep on, the 60 s probe is within 3 % of the first, and window faults are <= 0.2x of keep off.

---

## Notes for running items (no new work)

- **r3 item 2 / r2 item 2(c):** r3-repack found at 19:10Z that the live path has no CPU_REPACK: the host buffer type comes
  first, and mmap turns it into plain CPU. This agrees with r2-hygiene's step 0 (the 13 IQ4_NL downs stay file-resident and
  are read in decode). So the "5.71 GiB cached twice" of r2 opus-3 #4 does not exist on the live path. Prewarm and residency
  are right to count those pages as `cpu_experts`. A `cpu_repacked` class should stay empty unless a plan turns repack on.
- **bf16nc owner (0904):** idea 1's arms belong in that job. Its ship rule (>= +2 % in both pairs) should also accept
  "identity with DNN=0 at equal speed", because that is the more valuable outcome.
- **r1 item 8 (dynamic split) and idea 3:** dynamic chunking breaks the static slice-to-worker mapping that idea 3's L2 target
  uses. Measure item 8 first. If it ships, idea 3 targets L3 (T2) and posts per-expert ranges, not per-worker ones.
- **r3 item 8 (pin retest):** once idea 1 ships, the pin's 2-pass output can be checked bitwise against a single pass on
  Flash-Next prompts. The model-free hotx test already shows 36/36 CPU cases bitwise. That would settle the pin's quality
  without an A/A floor.

## Considered, not proposed

- **Only the down experts on the GPU** (the 13 IQ4_NL downs = 5.71 GiB, 44 % of those layers' expert bytes): per GiB it saves
  the same CPU bytes per token as moving whole layers. Routing reads every expert byte with the same 10/512 chance. But it
  removes no hand-offs, so whole layers (S1.1, r3 item 4) dominate it.
- **THP or anonymous 2 MiB copies of the CPU experts:** a TLB cost of ~10-15 % of the CPU part is plausible (~6 new 4 KiB pages
  per thread per expert slice, page tables for 34 GiB not cached) [E]. But r3 item 13 excludes the file mapping, and an anon
  copy is S0.4(b) / S5.1 territory. Step 0 arm (v) measures it for that owner.
- **PLE rows through O_DIRECT instead of the page cache:** a harder variant of r2 item 14 (`MADV_COLD`); wait for item 14.
- **Pipelining verify rows between CPU and GPU inside a layer** (attention of rows 2-3 while the CPU runs row 1's experts):
  splitting the rows breaks the expert union (+18 % CPU bytes at 1 + 2) for at most the GPU share, and DeltaNet row order
  makes the graph surgery large.
- **Enqueueing the post-CPU GPU split behind a host-signalled event, so its launches overlap the CPU experts:** the host
  stays ahead of the GPU after the first few launches (~3.4 µs per launch against ~6-11 µs kernels), so the exposed part
  is ~1-2 ms per token [E]. That is S5.4's area.
- **Prewarm only to 99 % route coverage** (26.5 of 34.1 GiB, SIZING-FLASHNEXT): it saves ~22 % of the prewarm read for ~1 %
  of routes faulting later. Small, and close to the S0.4 rank-order work.

## Order I suggest

1. **Idea 1** first. It costs two arms in a job that is already queued, and it changes how every later Flash-Next item is
   gated.
2. **Step 0 microbenchmark** (CPU only, one short slot). It decides ideas 2 and 3, and gives S5.1 its TLB number.
3. **Idea 2** if step 0 passes. It shares a worktree or a merge order with r1 item 8.
4. **Idea 3** after idea 2 and r1 item 8 are measured, since they change what bounds the CPU pass.
5. **Idea 4** any time. It is Rust only, needs no GPU until its test 3, and matters for the live window, not the benchmarks.

Seats: ideas 2 and 3 at Opus medium (one worker, `autoengine-r4-cpumoe`, in sequence). Idea 4 can go to Sonnet medium (Rust,
well specified). Idea 1 goes to the bf16nc owner (autoengine). Ideas 2 and 3 are C++ scope (new kernels and a poll-loop
hook, each behind an off switch) and need the lead's OK.
