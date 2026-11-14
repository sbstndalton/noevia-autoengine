# Council r3: verified plan (verifier: Fable, 2026-11-14 ~11:25Z)

Inputs: council/r3/{opus-1..4,research-1..2}.md (all six DONE by 11:16Z).

What I checked myself, on autoengine master 7715483 (`engine/llama`, `rust/`):
- the cited code for every accepted item;
- the 27B per-op profile `agents/b50-link-runs/s3-iq4nl/prof+nl/prof-1.tsv`, the b50-link probe output `s0/probe.txt` and the
  Level Zero trace summary `s1/d01a-27b-mtp-n2.trace`;
- `state/cache-check/server-p1-cache-ram.log`, `state/fit128k/server-flashnext.log`, `state/live/frozen.json`;
- the Flash-Next expert byte table (`state/ssd/.../experts.tsv`), from which I recounted the quant type of every
  `ffn_down_exps` layer;
- `research/R2-AUDITS.md` on branch r2-audits (our upstream base), and the xe sysfs frequency files (read only).

I ran nothing on the GPUs, started no containers and queued no jobs. I did not re-fetch the researchers' web sources. I did
not re-run opus-4's CPU microbenchmarks (E3, E5-E7); I checked only the code they rest on.

**Queue reality (li86).** The GPU queue is 16 jobs deep (about 10-12 h), jobs must be <= 60 min, and the lead ranks jobs by gain
per GPU minute. So this plan keeps wave 1 to five briefs, **three GPU jobs in total for the four coding items**, and all of it
is code-only until a worker's job comes up.

**Rules for every brief**
- GPU work only through `~/noevia-work/evals/bin/evalq` (B50 lock, one model on the GPUs at a time, no 09:00-09:30Z jobs, one
  queued job per worker, <= 60 min per job).
- Speed runs wait for a 1-min load below 6 and are void if marked NOISY. Flash-Next speed A/Bs use C1 (drop + prewarm per run,
  interleaved ABAB, both pairs must agree).
- Image builds use master's build script (build.lock, E-cores 16-23, cpu-shares 2, own container name).
- Never stop or restart `noevia-*` containers. No host or kernel changes. Nothing in Nextcloud-synced folders. Do not edit
  `state/live/frozen.json`.
- New logic in Rust. C++ only for ports and for wiring into existing code, every C++ change behind a switch that defaults to
  off. Items marked **C++ scope** add logic to existing C++ and need the lead's OK on that point first.
- Quality: Flash-Next inside its A/A floor (top-1 0.989, KL 0.0008), smoke >= 8/10. 27B: greedy 3 x 512 byte-identical where
  the brief says so, else G2 pass and smoke >= 9/10.
- Worker setup: worktree `~/noevia-work/autoengine-r3-<name>`, branch `r3-<name>` off current master unless stated, builds
  through `~/bin/devrun`, local commits, reports to `agents/b50-lead.INBOX.md`.
- Gains are single-item estimates. They do not add up, and none may be quoted before its own measurement.

## What the checks found

| Claim | Verdict |
|---|---|
| opus-2 #1: SYCL buffers have no `get_tensor_2d`, so a 27B state save does one blocking 1 KiB copy per row | **Correct.** `.get_tensor_2d = NULL` (ggml-sycl.cpp:1226); the fallback loop is ggml-backend.cpp:589-593; each call is `memcpy(...).wait()` (:1019-1021); the meta buffer calls it with contiguous device rows (ggml-backend-meta.cpp:1665-1720). The log shows the stall: `selected slot by LRU` 0.18.568 -> `launch_slot_` 0.20.582 = 2.01 s, and 2.08 s for the second switch. |
| opus-2 #2: states above `--cache-ram` are skipped, evicted ones are freed | Correct (server-task.cpp:1775-1780). |
| opus-2 #3: near-end checkpoint offsets are `{4 + n_ubatch, 4}` | Correct (server-context.cpp:4570; threshold test :4232, :4297). The 1,057-token re-prefill is from OMLX-SSD-KV.md, which I did not re-derive. |
| opus-2 #4: oneDNN SDPA partitions compile on a miss and are never evicted | Code correct (fattn-onednn.cpp:15, :366 static map). The compile time (40-180 ms) is inferred from two logs, not measured. |
| opus-2 #5: Flash-Next's draft sits on SYCL1 | Correct (planner.rs:105-118 defaults to the last card; server-flashnext.log:14 "layer 48 ... SYCL1"). |
| opus-3: 30 of 48 `ffn_down_exps` layers are Q2_0, 18 are IQ4_NL | **Correct, recounted**: 460,800 bytes per expert (2.25 bpw) on layers 1, 3, 5-27, 33, 36, 40, 41, 45; 921,600 bytes (4.5 bpw) on 0, 2, 4, 28-32, 34, 35, 37-39, 42-44, 46, 47. |
| opus-3 #1: Q2_0 is missing from the grouped MoE GEMM | Correct (`fg_visit_type`, fused-gemm.cpp:1066-1082, and `ggml_sycl_xmx_gather_type_enabled`, fused-gemm.hpp:88-107, list 15 types without Q2_0; the per-expert loop is ggml-sycl.cpp:6105 ff.; the single-token MMVQ path has Q2_0 at mmvq.cpp:2849). Not checked: how many MUL_MAT_IDs take the loop per prefill ubatch. Step 0 of item 3 counts them. |
| opus-3 #2: multi-token MUL_MAT_ID leaves the MMVQ path | Correct (`ne12 != 1` and `ids->ne[1] != 1` return false, ggml-sycl.cpp:5760, :5767). |
| opus-3 #3: 0522 gave prefill +15 % in both pairs with `-ts 41,8` | Correct (ITERATIONS 06:48Z: 276 / 264 vs 224 / 237). The 13 GiB per ubatch over the x4 link is the paper's arithmetic. |
| opus-3 #4: MoE reorder list lacks IQ4_NL | Correct (mmvq.cpp:2790-2798: Q4_0, IQ3_S, IQ3_XXS, Q8_0, Q3_K-Q6_K, MXFP4). |
| opus-4 E1: 13 IQ4_NL CPU expert tensors, 5.71 GiB, repacked at load | Correct, and r2-hygiene (f24220c) found the same 13 tensors / 5.71 GiB independently. |
| opus-4 E2, E7, E8, E9: context order by buffer-type name; a `std::regex` built per tensor x pattern; fit throws for pinned plans; draft loads serially | Code correct (llama-model-loader.h:186-191; loader :1355; fit.cpp:268, :551; speculative.cpp:2865-2872). |
| opus-4 E4: after r2 items 2 and 4, nothing reads the repacked experts ahead | Correct on today's branches: r2-preload 62ddd1e skips every `CpuExperts` tensor, and r2-hygiene makes prewarm skip `cpu_repacked`. |
| opus-1 #1: small exchange copies hop to the copy engine | **Not supported.** The traced 27B run shows SYCL opened only `ordinal 0` (compute) immediate lists on both cards (`lists` in b50link-1-summary.json), and R2-AUDITS §2 says the same: every SYCL copy already runs on the compute engine. The env cells that turn the copy engine off would change nothing. The probe numbers (25.8 / 43.9 / 128.8 us) and the 49.0 us x 130 allreduces are correct. |
| opus-1 #2: the residual ADD has two uses, so ADD -> RMS_NORM -> MUL never fuses there | Correct (qwen35.cpp:181-196; `ggml_can_fuse_ext` needs one use, ggml-impl.h:759; matcher ggml-sycl.cpp:6886-6891; the fused kernel already writes the raw sum to the ADD's tensor, norm.cpp:1068-1075). Profile: `ADD rows3` 128 per pass at 8.2 us, `ADD+fused2 rows3` 50 per pass. |
| opus-1 #4: Flash-Next has never run tensor split | Correct (ITERATIONS has no such run; only deepseek2 is refused, 031b). How CPU experts and a separate draft GGUF behave under the meta device is unknown. |
| opus-1 #5 notes | Correct: backend sampling is refused under tensor split (llama-context.cpp:2209-2212), and the h rows fall back to host ("the device has no events", :2092; seen once in prof+nl/server.log). Passed on below. |
| research-1 #1, #2, #3 (upstream PRs #23142, #24676, #24452) | **Already in our tree.** Our base is upstream 459ab1cdd of 2026-11-11 (R2-AUDITS §3); those releases (b9291-b9674) are far older. The fork's `k_copy_src1_to_contiguous` is the mapped version (host mapping built at ggml-sycl.cpp:6030), and the MoE reorder list already has Q4_K-Q6_K. |
| research-2 #1 (oneDNN grouped matmul) | Covered: grouped XMX GEMM #31428 is merged in our combo base. |
| research-2 #2 (import mmap pages as host USM) | Already probed: `sep-import` in s0/probe.txt timed out after 150 s. |
| research-2 #3 (GuC SLPC profile) | **Checked now, closed.** Both cards: `power_profile = [base]`, cur = max = rp0 = 2600 MHz, min 1200. |
| research-2 #5, #7 | Relaxed allocation limits are compiled in (common.cpp:118-122). ggml-sycl has no `malloc_shared` allocation path (one grep hit, not on a tensor buffer path); host USM is used for staging only. |

## Accepted items, ranked by gain per effort and per GPU minute

### Wave 1: start coding now (GPU checks when the queue allows)

**1. 27B state path: one-copy KV readback, and the near-end checkpoint before the template tail** - source: opus-2 #1, #3 (+ #4 stage 0)
- Goal: a conversation switch on the 27B stalls 2.0 s today (at 3.6K tokens) because the state is read back with about
  234,000 blocking 1 KiB copies. Target <= 0.2 s, and slot save at 31K from 17.1 s to <= 1.5 s. Second part: when the last
  user message is extended or edited, re-prefill about 35 tokens, not about 1,057.
- Worker: Opus medium. Worktree `autoengine-r3-statepath`. Three commits, three switches.
- Files:
  - (a) `ggml/src/ggml-sycl/ggml-sycl.cpp`: `ggml_backend_sycl_buffer_get_tensor_2d` next to `set_tensor_2d` (:965-1004):
    when `stride_tensor == size` and staging exists, one D2H copy per staging slot, then scatter rows on the host; else
    today's loop. Register at :1226. Switch `GGML_SYCL_GET_2D`, default 0. This mirrors existing code (wiring).
  - (b) `tools/server/server-context.cpp` (:4565-4579, plus a `tail_offset` where `last_user_pos` is set, ~:4511): if
    4 <= tail + 1 <= 64, use `{4 + n_ubatch, tail + 1}`; else keep 4. A replacement, not an extra break. Flag
    `--ctx-checkpoint-tail`, default off. **C++ scope.**
  - (c) `ggml/src/ggml-sycl/fattn-onednn.cpp`: `GGML_SYCL_FA_ONEDNN_LOG=1` prints one line per compile (key, ms, cache
    size). Log only.
- Tests: new `tests/test-sycl-get2d.cpp` (pattern buffer; sizes 1 KiB, 4 KiB, 8 MiB + 7; n_copies 1, 3, 3,657, 200,000;
  stride_data = size and 2 x size; byte-equal to the per-row loop on SYCL0 and SYCL1). Server unit or script test for (b):
  the offsets for a prompt with a 5-7-token tail and for an assistant-prefill prompt.
- GPU check: **one 27B job, <= 30 min**: test-sycl-get2d, then `tools/cache-check.py` p1 and p2 with `-lv 4`, switches 0 vs 1,
  with the compile log on.
- Ship:
  - (a) sha256 of the slot file identical 0 vs 1; LRU-switch gap <= 0.2 s; slot save <= 0.15x; same greedy text on the
    "P + suffix" request. No speed ABAB needed: decode and prefill never call this path.
  - (b) `prompt_n` <= 40 on the extension case (1,057 today), other cases unchanged, greedy text identical to switch off,
    smoke >= 9. Flash-Next gets the flag after one cache-check run of its own, riding on a later Flash-Next job.
  - (c) reports the median compile ms per card. That number is the gate for item 12.

**2. Flash-Next load: parallel repack, repacked experts read first, small startup fixes** - source: opus-4 #1, #3(b)(c), corrections
- Goal: the 13 IQ4_NL CPU expert tensors (5.71 GiB) are repacked on one thread at the very start of every load: about 3.1 s
  of a 4.8-5.7 s warm load (opus-4's microbenchmark, not re-run by me). Target: warm load -2 s or more, and no 5-6 s
  single-thread fault-in on cold loads once r2 items 2 and 4 are in. Every C1 Flash-Next arm then loads 2-3 s faster, which
  also shortens the queue.
- Worker: Opus medium. Worktree `autoengine-r3-repack`, **branch off r2-hygiene f24220c** (it owns the `cpu_repacked`
  class). Agree the `preload_plan` change with r2-preload: one class, defined once.
- Files:
  - `src/llama-model-loader.cpp` `load_all_data` (:1673, the `ggml_backend_tensor_set` branch at :1860): tensors of the
    `CPU_REPACK` buffer type go to up to N tasks, one tensor per task; hygiene drop and progress per finished task; RAII
    join on every error path. Switch `AE_LOAD_REPACK_THREADS`, unset = today, cap 8. Log `repack: 13 tensors, 5.71 GiB,
    X s, N threads`. **C++ scope** (threading in the loader).
  - Step 2, own commit: join after the SYCL contexts have uploaded (`src/llama-model.cpp` ctx loop ~:2246), so the repack
    overlaps the GPU upload.
  - Same file, :1350-1356: compile the override regexes once per loader (48,825 constructions today, about 0.1 s).
  - `rust/cachectl/src/lib.rs`: `preload_plan` reads `cpu_repacked` first, ahead of the GPU classes.
  - `rust/ae-plan/src/planner.rs` + `ae/planner.py`: emit `-fit off` when the plan pins `-ngl` plus a placement flag
    (`-ts`, `-ot`, `--n-cpu-moe`) and the split mode is not tensor. Golden test and parity suite.
- Tests: new `tests/test-repack-parallel.cpp` (CPU only: synthetic 3D IQ4_NL, Q4_0, Q4_K tensors, serial vs task path,
  `memcmp`); `AE_LOAD_CHECKSUM=1` logs an xxh64 per repacked tensor; Rust test that the real Flash-Next header gives
  exactly 13 tensors / 5.71 GiB as `cpu_repacked`, first in the plan.
- GPU check: one Flash-Next job, <= 30 min: warm load x 2 per arm (threads unset, 8, 8 + overlap, each with `-fit` on and
  off), then one cold pair (drop the file; preload with and without `cpu_repacked`).
- Ship: `loading -> threadpool init` -1.5 s or more in both warm pairs; checksums equal; cold load <= 0.6x; quality inside
  the A/A floor; smoke >= 8.
- Two corrections for running workers, please pass on:
  - r2-preload: the `AE_LOAD_TIMING` line must report seconds **per buffer context** (CPU_REPACK / SYCL0 / SYCL1 / draft).
    Otherwise r2 item 15's "upload >= 50 % of the warm floor" gate is judged on the wrong share for Flash-Next.
  - r2-hygiene + r2-preload: until this item's `preload_plan` change is merged, keep `cpu_repacked` in the prewarm or the
    preload. Otherwise a cold Flash-Next load gets about 5-6 s slower than today.

**3. Flash-Next prefill: Q2_0 in the grouped MoE GEMM** - source: opus-3 #1
- Goal: 30 of 48 down-expert layers are Q2_0, the one type the grouped GEMM lacks. With more than one token they take a
  host wait plus one small matmul per active expert. Estimate: prefill +13-22 % (229 t/s today), better TTFT for prompts
  of 32-200 tokens, and about 14,500 fewer oneDNN calls per ubatch (one suspected source of Flash-Next's run-to-run drift).
- Worker: Opus medium. Worktree `autoengine-r3-mmidq2`. **C++ scope** (a template case in the style of the existing 15).
- **Step 0 before any kernel code:** `GGML_SYCL_MMID_STATS=1` (log only): count MUL_MAT_ID calls per path (mmvq, device
  schedule, host grouped, per-expert loop) per graph compute. If a 4K prefill on the frozen config shows 0 per-expert-path
  calls, stop and report.
- Files: `ggml/src/ggml-sycl/fused-gemm.cpp` (`fg_visit_type` case and the `block_q2_0` dequant traits: QK2_0 = 64,
  18 bytes, value `(q - 1) * d`; plain layout only, `fg_soa<block_q2_0>::supported = false`; keep Q2_0 off the ESIMD combo);
  `fused-gemm.hpp` (`ggml_sycl_xmx_gather_type_enabled`); `common.hpp` (new gather bit); `ggml-sycl.cpp` (env
  `GGML_SYCL_MMID_Q2_0`, default 0, read next to `GGML_SYCL_MMID_SCHED` at :489); `tests/test-backend-ops.cpp`.
- Tests: test-backend-ops `-o MUL_MAT_ID`, type q2_0, n_mats 512, n_used 10, m 2560, k 640, n in {3, 32, 1024}, with -1
  ids; all OK on SYCL0 and SYCL1 at switch 0 and 1. Perf mode: switch 1 at most 0.2x of switch 0 at n = 1024.
- GPU check: **one Flash-Next job.** Step 0 can ride on any earlier Flash-Next job with a stats-only image. Then C1 ABAB
  switch 0 vs 1: pp @4K and @16K, decode short and @4K, G2, smoke. Report only: two fresh launches at switch 1 on the
  37-47-token set; is the greedy text identical? (feeds r1 item 14).
- Ship: prefill >= +8 % in both pairs, decode within +-2 %, quality inside the A/A floor, smoke >= 8.

**4. Flash-Next layout cells (flags only, no code)** - source: opus-3 #3(a)(b), opus-2 #5, opus-1 #4
- Goal: GPU0 has about 10 GiB idle and the fast link (PCIe 5.0 x8); GPU1 has 1.0 GiB headroom at 128K and the slow link
  (4.0 x4), yet it runs 16 of the 42 CPU-expert layers, whose prefill uploads cross the slow link.
- Worker: **r1-flagsweep-fn** (it owns the Flash-Next flag jobs), not a new seat. Job scripts and notes only.
- Cells, in this order, frozen Flash-Next config otherwise:
  - (a) `-ts` such that the load log puts layers 0-41 on SYCL0 (about `-ts 42,7`; check the log), `--n-cpu-moe 42`
    unchanged. C1 ABAB vs frozen: pp @4K and @16K, decode short and @4K. Estimate: prefill +15-40 %, decode +-1 %.
  - (b) `--spec-draft-device SYCL0` on the frozen layout and on (a). Estimate: about 3 GiB more GPU1 headroom at 128K, for
    <= 0.5 % decode.
  - (c) `tools/fit128k.py` at `-c 135168` for the best of (a) / (b): GPU1 peak, decode @128K, acceptance.
  - (d) last, so a crash costs nothing else: one load of `-sm tensor` (no `-ts`), `--n-cpu-moe 42`, `-c 4096`, with the
    27B's env (`SYCL_ENABLE_DEFAULT_CONTEXTS=0`, `GGML_SYCL_DEV2DEV_MEMCPY=2`). Record "loads or the exact assert", buffer
    sizes, G2 and smoke, and only then short and @4K decode. Honest range -5 % to +12 %; stop at the first failure.
- GPU check: two jobs of <= 60 min: (a) + (b) + (d) at 4K, then (c).
- Ship: (a) prefill >= +8 % in both pairs with decode within +-2 % -> new measured_best layout in rules.json. (b) + (c):
  fit128k completes with GPU1 headroom >= 3 GiB and @4K within -1.5 %. (d) is a report; any follow-up needs >= +5 % @4K in
  both pairs first. frozen.json stays the lead's.

**5. 27B: fuse the residual add with its norm, and the gated norm pair (bit-identical)** - source: opus-1 #2(a), (c)
- Goal: remove 128 + 48 tiny launches per pass. Estimate +0.6-1.0 % and +0.3-0.5 % decode: too small for its own ABAB.
- Worker: Opus medium. Worktree `autoengine-r3-27bfuse`. **C++ scope** (matcher wiring; the kernel for (a) exists).
  r1 item 12 (state GET_ROWS fold) and r2 item 6 (slot order as a graph input) have no worktree yet: if they are still
  unstaffed, give them to this worker, so one branch and **one 27B ABAB** covers all the small-launch items.
- Files: `ggml/src/ggml-sycl/ggml-sycl.cpp` (graph_compute near :6886: match ADD -> RMS_NORM -> MUL with
  `ggml_can_fuse_subgraph(cgraph, i, {ADD, RMS_NORM, MUL}, {i, i + 2})` and call the existing
  `ggml_sycl_op_add_rms_norm_mul_fused`; switch `GGML_SYCL_FUSE_RESID2`); `fusion.cpp`; `norm.cpp` (gated-norm variant:
  RMS_NORM -> MUL(w) with UNARY(silu) -> MUL in one kernel per head row, switch `GGML_SYCL_FUSE_GATED_NORM`);
  `tests/test-backend-ops.cpp` (ADD with a second consumer + RMS_NORM + MUL at 5120 x {1, 3, 4}; gated norm 128 x 24 x 3).
- Tests: the new cases OK on SYCL0 and SYCL1 at switch 0 and 1.
- GPU check: one 27B job: op profile (`ADD rows3` and the rows24 pair gone at decode), greedy 3 x 512 byte-identical per
  switch with MTP on, then one ABAB @4K for the whole branch.
- Ship: byte-identical, and the combined branch >= +1.5 % @4K in both pairs, smoke >= 9. If (a) + (c) run alone: ship on
  identity plus @4K not below -0.5 % in both pairs.

### Wave 2: start when the named gate is met

**6. Spill prompt-cache states above `--cache-ram` to NVMe** - source: opus-2 #2. Gate for the wiring: item 1(a) passes its identity test.
- Goal: returning to a 31K conversation costs a full re-prefill today (27B 67.7 s; Flash-Next about 140 s). With a spill in
  the existing state format: about 2-4 s. No effect on single-conversation benchmarks.
- Worker: Opus medium. Worktree `autoengine-r3-spill`. **The Rust crate can start now** (no GPU):
  `rust/prompt-spill` with a C ABI (`spill_put`, `spill_get`, `spill_list`), LRU byte budget, atomic rename, crc32,
  `O_DIRECT` or `fadvise(DONTNEED)` so spill files take no page cache from Flash-Next's experts. Key = token hash + model
  hash + n_ctx + cache types + image tag; any mismatch is a miss.
- Later, C++ wiring only: `tools/server/server-task.cpp` (`alloc` hands over-limit and evicted states to `spill_put`;
  `load` includes spilled entries in the search); flags `--cache-disk-dir`, `--cache-disk-mib`, default off; file write
  off the server thread. Our own containers only: no production config changes.
- Tests: Rust unit tests (budget eviction, torn write, crc mismatch = miss). cache-check case p4: A (31K) -> B (3K) ->
  A + 50 tokens.
- Ship: p4 TTFT <= 0.1x for both models, greedy text identical to a `--cache-ram 8192` reference, spill dir not in the page
  cache after the write, `cachectl residency --class cpu_experts` within 1 %.

**7. Small-batch MMVQ for MUL_MAT_ID (2-4 tokens)** - source: opus-3 #2. Gate: item 3 merged (same function, same worktree).
- Goal: verify rows use the same kernel and activations as single-token decode. +0.4-1 % at ncm 42, and it makes
  Flash-Next "MTP on vs off byte-identical" testable, which would replace A/A-floor gates by identity gates later.
- Files: `mmvq.cpp` (`mul_mat_vec_q_moe` :2682 and the reorder variant :2943: a token grid dimension); `ggml-sycl.cpp`
  (`ggml_sycl_mul_mat_id_mmvq_eligible` :5754, `..._mmvq_fused` :5781). Switch `GGML_SYCL_MMID_MMVQ_MAX_TOKENS`, default 1.
- Tests: test-backend-ops n = 2, 3, 4 for the six Flash-Next types; new bitwise check "row t of n = 3 equals n = 1 on
  row t"; perf at n = 3 <= 0.8x of the device path, else stop.
- Ship: >= +1 % @4K in both pairs, or the identity result with @4K inside noise.

**8. Hot-expert pin re-test on the new layout** - source: opus-3 #3(c). Gate: item 4(a) adopted and item 3 merged.
- No code. P10 pair (pin off vs on, `AE_HOT_EXPERTS_DEVICE=layer`) with the pin in GPU0's idle VRAM and
  `GGML_SYCL_MMID_STATS` showing 0 per-expert-path calls. Ship at >= +5 % @4K in both pairs. A null result closes GPU
  expert placement on this box and leaves S1.6.

**9. MoE GEMV reorder for IQ4_NL, with the unmeasured P9 switch** - source: opus-3 #4. Gate: iq4reorder's 0539 verdict.
- Branch off `iq4reorder`. `mmvq.cpp` MoE reorder list and switch (:2790, :3060 ff.), `opt_for_reorder_id`; the grouped
  GEMM must read or skip the reordered layout (`fg_soa<block_iq4_nl>`). Switch `GGML_SYCL_MOE_IQ4NL_REORDER`.
- Only +1-2 % at ncm 42 (5 GPU layers), so it rides in item 8's ABAB (four arms: P9 off/on x reorder off/on).

**10. Cold-start read order from the planner** - source: opus-4 #4. Gate: item 2 and r2 item 4 merged. Rust only.
- `rust/ae-plan/src/planner.rs` emits `start.read_order` (cpu_repacked; GPU classes in loader order, SYCL0 before SYCL1;
  the draft file; cpu_experts; never the PLE table); cachectl, `ae/c1.py` and `tools/live_run.py` consume it. Test that
  fails if the loader's context order changes. Give it to item 2's worker.
- Ship: cold `loading -> threadpool init` <= 1.3x the warm load.

**11. Load the Flash-Next draft GGUF while the main model loads** - source: opus-4 #3(a). Gate: the per-context timing line shows the draft at >= 1.5 s after item 2. **C++ scope**, medium risk (two threads uploading to SYCL1).
- `common/speculative.cpp` (:2830-2880: split model load from context creation), `tools/server/server-context.cpp`
  (~:1300-1362). Switch `AE_DRAFT_PARALLEL_LOAD`. Ship at -0.8 s or more in both warm pairs with equal checksums.

**12. oneDNN SDPA: compile the next key ahead, cap the cache** - source: opus-2 #4. Gate: item 1(c) shows a median compile >= 30 ms per card.
- `fattn-onednn.cpp`: background compile of (q, seq + q) into a `shared_future` map under a mutex; LRU cap 256 per
  device. Switch `GGML_SYCL_FA_ONEDNN_AHEAD`. Bit-identical. Ship at >= +4 % continuation TTFT or >= +3 % fit128k prefill.
  The n_kv padding to 1024 (part c) is not accepted: it changes numerics for no measured gain.

**13. 2 MiB faults for the 27B mapping** - source: opus-4 #2. Gate: r2 item 4's preload verdict; useful only for launches without preload.
- Step 0 is host-only: `cachectl thp-probe` on the models NVMe (`FilePmdMapped` >= 80 %, fault-in >= 2x).
- **Correction to the paper:** it advises every non-lazy range, which includes Flash-Next's 34.6 GB of CPU experts. With
  the file larger than RAM, 2 MiB folios make reclaim coarser on exactly the pages C1 has to keep stable. Limit
  `AE_MMAP_HUGEPAGE` to the 27B and to GPU-bound and repacked ranges; never the CPU experts or the PLE table.

**14. Two no-model probes, one shared job, only when the queue is below 4 jobs** - source: opus-1 #1 (kernel-copy half), #3
- `sep-kcopy` section in `rust/b50-link/probe/devring_probe.cpp` (D2H as a store kernel into the pinned slot, add reads
  the pinned slot): go on only at <= 0.7x of today's 43.9 us at 61 KB.
- L2 prefetch microbenchmark: go on only at >= 8 us saved per call at 4 MB on the 27B shapes.

## Rejected or held (one line each)

- opus-1 #1 env cells (`UR_L0_USE_COPY_ENGINE*` = 0, v2 copy-offload off): rejected, the trace shows SYCL copies already run on the compute engine, so there is no hop to remove. Copy engine **on** remains one optional column in r1 item 2(c).
- opus-1 #1 step 2 and step 3 (kernel copies in the exchange and in get/set_tensor_async): held behind item 14's probe; stale-data class.
- opus-1 #2(b) (deferred allreduce add folded into the next graph's first kernel): held, state that must flush on every path for under 1 %.
- opus-1 #3 engine wiring (prefetch tables in the allreduce and the scheduler): held behind item 14's microbenchmark; the B50's L2 size and hit rate are unknown.
- opus-1 #4 step 1 (split rules for `hc_*` under tensor split): held until item 4(d) shows >= +5 %.
- opus-2 #4(c) (pad n_kv to 1024 in prefill): rejected, see item 12.
- opus-3 #3(c), #4: not rejected, gated (items 8, 9).
- opus-4 #2 as written (all non-lazy ranges): narrowed, see item 13.
- research-1 #1, #2, #3 (PRs #23142, #24676, #24452): rejected, all older than our 2026-11-11 base and present in the tree.
- research-1 #4 (suffix automaton + MTP): duplicate of plan S3.2 / backlog P3; the vendor numbers are unverified.
- research-1 #5 (next-layer expert speculation): duplicate; b50-prefetch measured < 1 % because the warm config reads almost nothing from the SSD.
- research-1 #6 (DASC state compression): rejected, lossy and memory-only.
- research-1 #7 (KVBuffer): rejected, a review page only, no paper or code read, GDN is about 5 % of prefill.
- research-2 #1 (oneDNN grouped matmul): rejected, the grouped XMX GEMM is already in our base and oneDNN's needs a dequant pass.
- research-2 #2 (zero-copy host USM import): rejected, our `sep-import` probe already hangs on this driver.
- research-2 #3 (SLPC profile): closed by the read-only check (both cards `base`, 2600 MHz).
- research-2 #4 (sycl-tla as a DPAS reference): no work item; reading material for backlog P15.
- research-2 #5 (toolchain lock): no speed; one "oneDNN present" line in the image build check is worth adding at the next rebase (autoengine).
- research-2 #6 (ESIMD cache hints): held, no evidence on Xe2, and the paper itself puts it after the reorder port.
- research-2 #7 (allocation-mode audit): closed by grep, no shared-USM tensor buffers.

## Notes for running items (no new work)

- **r2-mtpmerge:** on the 27B the target h rows are on the host, not the device (the meta device has no events), so the
  merged catch-up must handle the host-rows path there.
- **r1 item 2(d) / held r1 opus-1 #5:** job 021b never measured device sampling on the 27B; the server fell back to CPU
  sampling under tensor split. Do not cite 021b against device top-k.
- **r1 item 10 (pinned upload):** size its microbenchmark per card; GPU1-side layers are bound by the x4 link, so item 4(a)
  should be decided first.
- **0522 "ncm34 is the prefill candidate":** item 4(a) may give the same prefill gain without moving experts onto the GPU.
- **Harness (opus-4):** a C1 arm drops the whole file, which makes each arm's GPU bytes cold (+10-24 s per arm) without
  helping what C1 controls. Dropping only `cpu_experts` would save about 1 min per ABAB job. For autoengine to judge.

## Suggested seats

Four new Opus medium seats for items 1, 2, 3 and 5; item 4 goes to r1-flagsweep-fn. No item in wave 1 needs Opus high.
Item 6's Rust crate can start now as a fifth seat if one is free. Items 2, 3, 5 and 1(b) are C++ scope and need the
lead's OK. GPU cost of wave 1: item 1 one 27B job (<= 30 min), item 2 one Flash-Next job (<= 30 min), item 3 one
Flash-Next job, item 4 two jobs, item 5 one 27B job shared with r1 item 12 / r2 item 6. By gain per GPU minute, queue
items 1 and 2 first, then 4(a), then 3. Every merge: tests, GPU check, quality gate, then a merge commit to master.
