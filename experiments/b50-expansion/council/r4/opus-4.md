# Council r4, member 4 (Opus): planner, defaults, startup and cold start

Pass of 2026-11-14, finished 19:49Z. Read-only: no GPU, no containers, no evalq jobs, no edits outside `council/r4/`.

**What I read.**
- Plans and status: r1/r2/r3 VERIFIED-PLAN, my r3 paper, b50-lead.STATUS (last 60 lines), ITERATIONS.md (to 19:40Z),
  BACKLOG-ENGINE.md, the LIVE-TEST-RUNBOOK claim sheet, and the status files of r3-repack, r3-statepath, r1-coldstart,
  r2-preload and r2-hygiene.
- Code on master (`engine/llama`): `tools/server/server-context.cpp`, `server-task.cpp`, `common/common.h`,
  `ggml-sycl/ggml-sycl.cpp` (set/get tensor), `ggml-sycl/dpct/helper.hpp`, `tools/live_run.py`, `rust/ae-plan`.
- Logs, all already on disk: 13 27B demoq server logs, 4 Flash-Next demoq logs, cache-check p1/p2a/p2b,
  topkmask ab, hygiene ab/ab2 (30 server logs with timestamps).
- Host: `free -g`, and `systemctl --user show` for evalq and dev.slice. Read only.

**A correction to my own r3 paper first.** My r3 item 1 (parallel CPU repack) rested on a false premise. On the live
path the host buffer type comes before CPU_REPACK, so the mmap'd experts are never repacked (r3-repack step 0, 19:10Z;
r2-hygiene 0561 residency). I had checked the repack code and the buffer-type list, but not a load log of the real
config. This time every number below comes from a log of the frozen or measured config, or from the exact code line
that runs there.

**Not repeated** (in flight, decided or accepted):
- r1-coldstart: parallel prewarm. r2-preload: GPU bytes ahead and `AE_LOAD_TIMING`. r2-hygiene: hygiene default.
- r2 item 15: per-device upload. r1 2(e): `dio`. r3 item 13: THP. r3-repack: `-fit off` and regex once.
- r3-statepath: GET_2D and the checkpoint tail. r3-spill: NVMe spill. r1 item 1(a): op-offload threshold sweep.
- r1 item 13: planner memory model. C1 drop scope: not adopted, 19:20Z.

## New evidence (all from existing logs or code)

| # | Finding | Evidence |
|---|---|---|
| N1 | **27B: every short request has a flat ~310-340 ms prompt floor.** Prompts of 6 to 35 tokens all take 274-394 ms (about 300 samples). Bulk prefill runs at 433 t/s (2.3 ms/token), so only ~70 ms of the floor is token work. Flash-Next: 440-760 ms for 14-31 tokens. | `state/demoq/server-27b-*.log` and `server-fn-*.log`, "prompt eval time", tabulated by token count |
| N2 | **Cause (code): one short chat turn costs 3 decodes and 2 blocking state readbacks.** The prompt loop breaks the batch at the last user start (`pos == last_user_pos` always breaks, server-context.cpp:4555-4562). It breaks again 4 tokens before the end (`checkpoint_offsets = {4 + n_ubatch, 4}`, :4570). It creates a checkpoint *before* each of those batches is decoded (:4625-4640): a PARTIAL readback of the target and the draft state. Per checkpoint that is 112.6 MiB on Flash-Next (57 ms measured), and 299.3 MiB for 2 checkpoints on the 27B, so ~150 MiB each. | code; topkmask fit-on.r1 log (create_check 27.372 -> 27.429 s); cache-check p2a ("appended 2 context checkpoint(s) (299.291 MiB)") |
| N3 | **The prompt-cache save runs on the next request's critical path.** It happens when a slot is picked for a new task (server-context.cpp:1904-1914, `prompt_save` -> `prompt_load`). States larger than `--cache-ram` are skipped entirely (server-task.cpp:1774-1779). | code |
| N4 | **Every launch path hard-codes `--cache-ram 2048`** (live_run.py:239-240; frozen.json 27B). A 31K-token 27B state is 1.95 GiB of KV + 299 MiB of checkpoints + 123 MiB of draft state = ~2.4 GiB, so it is never cached. Returning to that chat re-prefills **67.5 s**. Restoring the same state from a file takes **~1.9 s** (p2b: checkpoints at 12.61 s, draft at 12.84 s), then a 4-token pass of 246 ms. Saving it costs ~16 s today (p2a: 1.17.42 -> 1.33.44), the slow readback that r3-statepath (a) fixes. | cache-check p2a/p2b logs and result.json |
| N5 | **The 27B needs almost no host RAM while it serves.** Weights live in VRAM, and hygiene drops the dense file pages. MemAvailable is 47-48 GB at 128K (fit128k, cache-check). The host has 61 GiB. | fit128k, cache-check result.json `mem_loaded_gb 48.0`, `free -g` |
| N6 | **Flash-Next's first request costs ~7.5-8.4 s more than the same request later.** 58 tokens take 9.4-10.3 s on request 1, and 49-56 tokens take 1.9 s on request 2, in all three topkmask arms. The cost sits inside the first ≥32-token batch, after `fg_pick_combo` (18.58 -> 27.37 s). That points to runtime kernel builds (oneMKL/oneDNN through IGC) plus first-touch page-table setup of the offloaded CPU experts. The image is AOT for ggml's own kernels only (`GGML_SYCL_DEVICE_ARCH=bmg_g21`). The container's driver compiler cache lives in the throwaway container filesystem, and opcheck even sets `SYCL_CACHE_PERSISTENT=0`. **r1 item 9, which covers this, has no worktree or seat.** | topkmask ab logs; engine/build-*.sh; opcheck-iq.sh:54; `ls -d autoengine-*` |
| N7 | **Process start to first log line (SYCL device init) is 0.15-2.43 s, median 0.86 s, in two clusters (0.2-0.3 s and 0.7-1.3 s).** No launch path sets `ONEAPI_DEVICE_SELECTOR`. Without it, dpct builds `sycl::device(default_selector_v)` and walks `get_platforms()` over every UR adapter, OpenCL GPU and CPU included, only to keep the "level-zero" platform (helper.hpp:911-947, :1044-1060). | 30 server logs; frozen.json; rules.json `tensor_env`; code |
| N8 | **With hygiene on, Flash-Next's whole post-load tail (draft GGUF + both contexts) is 0.87-0.93 s** (4 runs, hyg1). With hygiene off it is 2.5-4.1 s. | hygiene ab/ab2 logs, "threadpool init" -> "model loaded" |

---

## 1. 27B: keep long chats in the RAM prompt cache, and save them while idle (planner default + small server change)

**What.**
- (a) **Planner-owned `--cache-ram` per model.** `ae-plan` emits it from the memory model. 27B: 12288 MiB, enough for
  one 128K chat (8 GiB KV + ~1 GiB checkpoints) or about five 31K chats. Flash-Next: stays 2048, because its host RAM
  is the expert page cache. `live_run.py` and `ae-launch` take the value from the plan and stop hard-coding 2048 (N4).
- (b) **Save on idle, not on the next task** (`--cache-idle-save-ms N`, default 0 = today). In the server loop's idle
  wait, after N ms with no new task, call the existing `slot.prompt_save(*prompt_cache)` for a released slot whose
  state is not cached yet. At the next LRU pick, `alloc()` then finds "prompt is already in the cache, skipping"
  (server-task.cpp:1757-1763), so the readback leaves the new chat's TTFT path (N3). A new task that arrives during
  the save waits for one copy at most. The save is the same call as today, just earlier.

**Expected gain.**
- Returning to a 31K 27B chat after another chat: TTFT **67.5 s → about 2-2.5 s** (N4's measured file restore plus
  the 4-token pass; RAM is faster than the file).
- Switching away from a long chat: today the save is skipped (over the limit). With (a) alone, the switch would pay
  the save, which is why (b) comes with it. After r3-statepath (a) that save is ≤ 1.5 s at 31K, and (b) moves it into
  idle time.
- Single-conversation benchmarks: no effect. Output: unchanged, because a restore is an exact state copy (cache-check
  p2 already checks the greedy text).
- This makes r3 item 6 (NVMe spill) **Flash-Next-only**. The 27B gets the same result from RAM with no new crate.

**Effort.** XS for (a): planner, launch and parity. S for (b): about 30 lines in server-context.cpp plus a flag.
**C++ scope** for (b).

**Risk.** Low.
- 12 GiB of anonymous memory on a 61 GiB host: MemAvailable stays ≥ 35 GB (N5), above the 18 GB rule. Under pressure
  it can swap, which makes a restore slow but not wrong.
- The cache dies with the container, so a model switch frees it.
- (b) must skip slots that are processing, and skip child or stateless tasks, as the existing `cache_idle_slots`
  block does (:3096-3110).

**Gate.** r3-statepath (a) passes its identity test. Without it the 31K save costs ~16 s.

**Files.**
- `rust/ae-plan/src/planner.rs`: `base_config` (:48) gets `cache_ram_mib`, from the memory model where r1 item 13
  lands, a fixed per-model value until then. Plus `ae/planner.py` for parity.
- `tools/live_run.py`: `build_run_argv` (:236-240). `rust/ae-launch`. `rules.json`: 27B `measured_best` flags.
- `tools/server/server-context.cpp`: idle path of the main loop, next to the `cache_idle_slots` block (:3096). Plus
  `common/arg.cpp` and `common/common.h` for the flag.

**Test that proves it.**
- Rust and Python: the plan emits 12288 for the 27B and 2048 for Flash-Next, and `live_run` argv carries the plan
  value (golden test).
- Server unit test (`tools/server/tests`, unit test or a QA-named script): after a completion and N ms idle, the
  cache holds the slot's state, and the next LRU pick logs "already in the cache, skipping".
- GPU, one 27B job of ≤ 30 min on cache-check with a new case **p4**: A (31K) → B (3K) → A + 50 tokens, then
  B + 20.
  - Arms: `--cache-ram 2048` (today) vs 12288 + idle save.
  - Ship: A + 50 TTFT ≤ 0.1x, greedy text equal to a fresh-prefill reference, B's TTFT not worse than today by
    more than 0.2 s, MemAvailable ≥ 30 GB throughout.

## 2. One decode per short chat turn: end-of-generation checkpoint, merged near-end split (C++ scope, switch off)

**What.** Today a short turn costs 3 decodes and 2 readbacks before its first token (N2). The two extra splits exist
so that a regenerate or an edit can resume from a checkpoint:
- the user-start split, for an edit of the last user message;
- the L-4 split, for a regenerate.

Both can resume from one checkpoint taken at the end of the previous turn's generation. That point is exactly where
the next turn's cached prefix ends, and the readback happens after the last token has been streamed.

- (a) At `release()` (server-context.cpp:664), for completion tasks on a hybrid or recurrent model, call
  `create_checkpoint(slot, 0, pos_min, pos_max)`. Tag it `end_of_gen`. Keep at most one per slot; it replaces the
  previous one. This is the same state copy as a prompt checkpoint, `update_dft` and the speculative state included.
- (b) In the prompt loop (:4555-4580), if an `end_of_gen` checkpoint sits exactly at the cached end, and the uncached
  span L − P_gen ≤ T, then do **not** break at the user start or at L-4. Decode the span as one batch and create no
  checkpoint before it. Otherwise, today's logic applies unchanged.
- **T is a planner default per model.**
  - Flash-Next: T ≤ 31, so that the merged batch stays under the op-offload threshold (`GGML_OP_OFFLOAD_MIN_BATCH`,
    default 32). Otherwise the merge would cross the CPU-expert upload cliff (r3 opus-2's 25 → 49-token TTFT jump,
    N6's 49-56-token requests at 1.9 s). If r1 item 1(a) moves the threshold, T follows.
  - 27B: T = 64, since one pass is flat up to ~35 tokens (N1). The plan can tune it.

**Why no case gets slower when the span is ≤ T.** Today a regenerate restores the L-4 checkpoint and decodes 4 tokens:
one pass. With this item it restores `end_of_gen` and decodes ≤ T tokens: also one pass, and in the same batch shape
as the first time, so the regenerate is bit-identical to the first answer. An edit of the last user message is also
one pass either way. Above T, nothing changes.

**Expected gain** (N1, N2; estimates until step 0 measures each part).
- 27B short-turn TTFT **~320 ms → ~120-180 ms**: two of three passes and both pre-decode readbacks leave the path.
- Flash-Next: **~600-760 → ~250-400 ms**. Its passes are ~110-150 ms, plus 2 x 57 ms of checkpoints.
- This applies to every chat turn whose new text is short, which is most follow-up turns, and to tool-call round
  trips: the tool result plus template is often under T.
- No change to decode speed or long-prompt prefill.

**Effort.** S-M: about 60 lines in server-context.cpp plus a flag `--ctx-checkpoint-merge-max T` (default 0 = off).
r3-statepath edits the same lines (:4565-4579) for its `--ctx-checkpoint-tail`, so give this to that worker as
part (d).

**Risk.** Medium.
- Checkpoint bookkeeping: `end_of_gen` must be invalidated when the slot is cleared, when the LCP does not reach
  P_gen (template re-rendered the reply differently: fall back to today's path), and on `memory_seq_rm`.
- Numerics: a merged span runs as one batch instead of two, so the first token's logits are not bit-identical to
  today's split. Both are exact computations of the same prompt. Judge on G2, not on identity.
- r2 item 11 (generation-time checkpoints) proposes a related mechanism for a different reason. If both are built,
  they share the `end_of_gen` checkpoint.

**Files.**
- `tools/server/server-context.cpp`: `release()` :664; `create_checkpoint` :2741 (tag field);
  `common_prompt_checkpoint` (tag); prompt loop :4555-4580 and the pre-decode checkpoint block :4605-4640.
- `common/arg.cpp` and `common/common.h` (:663-665 neighbourhood) for the flag.
- `rust/ae-plan/src/planner.rs` + `ae/planner.py`: T per model, derived from the op-offload threshold for MoE plans
  with CPU experts.

**Tests that prove it.**
- Step 0, measure first: in r3-statepath's queued 27B job (0710), add 10 short QA-named follow-up turns at `-lv 4`.
  The timestamps split each turn into the 3 decodes and the 2 `create_check` lines. Stop if the two extra decodes
  plus readbacks add up to < 100 ms per turn.
- Unit (`tools/server/tests/unit`, test-server-component). For a 2-turn chat with a 12-token second turn:
  - switch on: 1 decode batch and 0 pre-decode checkpoints;
  - switch off: 3 and 2;
  - spans over T: identical to off;
  - an edit of the last user message and a regenerate both restore `end_of_gen`.
- GPU, one job per model, multislot-style transcript of 10 QA turns (reasoning on, 2 tool calls), switch 0 vs 1:
  - median TTFT of turns with span ≤ T at ≤ 0.6x;
  - turns with span > T unchanged (±5 %);
  - regenerate text byte-identical to the first answer at switch 1;
  - G2 top-1/KL inside the floor (27B: G2 pass, smoke ≥ 9; Flash-Next: A/A floor, smoke ≥ 8).

## 3. Startup env pack, flags only: Level Zero-only device init plus a persistent driver compiler cache

**What.** One small launch change, measured in one job. Part (b) is the **flags-only half of r1 item 9**. r1 item 9 was
accepted in r1 but has no seat or worktree, and N6 shows it is now the largest startup cost left.
- (a) `ONEAPI_DEVICE_SELECTOR=level_zero:gpu` in the planner's base env for both split modes. dpct's own filter
  already keeps only the Level-Zero platform (helper.hpp:911-947), so the device list, order and names are the same.
  The SYCL runtime simply stops initialising the OpenCL adapter, the GPU ICD and the CPU OpenCL runtime it then
  discards (N7).
- (b) A named docker volume `ae-kcache` mounted at `/kcache`, with `NEO_CACHE_PERSISTENT=1`,
  `NEO_CACHE_DIR=/kcache/neo`, `SYCL_CACHE_PERSISTENT=1` and `SYCL_CACHE_DIR=/kcache/sycl`, on our own containers
  only. The driver's compiler cache then survives container restarts. It is keyed by the driver/compiler version and
  the kernel source, so a driver update misses safely and does not reuse stale binaries.

**Expected gain.**
- (a) Startup: **−0.3 to −0.8 s per server start**, and the slow 0.7-1.3 s cluster should disappear. N7's low
  cluster shows the floor is ≤ 0.3 s. This is an estimate: I could not run a container to split the time.
- (b) **Flash-Next first request: up to −6 to −7 s** from the second start on, if N6's cost is mostly kernel JIT.
  The 27B is smaller: request 1 is 414 ms vs 310-340 ms later.
- Every C1 arm (4 per Flash-Next job) and every test-backend-ops run gets both, so jobs get shorter too.
- Outputs are bit-identical: same devices, and the cached binaries are the ones the driver would build.

**Effort.** XS. Env and a volume in `planner.rs` (`base_config` env :53, `tensor_env` :649), `ae/planner.py`,
`tools/live_run.py` `build_run_argv`, `rust/ae-launch`, and `evals` run scripts. No engine code. Leave
`SYCL_CACHE_PERSISTENT=0` in opcheck, where a cold build is the point.

**Risk.** Low.
- If the selector string does not match, dpct throws "can not find preferred GPU platform" at once: a visible
  failure, not a silent one.
- Cache dir growth: cap it with a size check in the launcher, e.g. clear it if over 2 GB.
- Nothing touches production containers. Their router owner decides separately, as r2 item 13 says.

**Test that proves it.** One job, ≤ 20 min, mostly no model compute.
- Step 0, (a) alone: 6 fresh starts per arm of `llama-server --list-devices` (or `test-backend-ops -o NONE`),
  interleaved, unset vs `level_zero:gpu`.
  - Gate: the device lines are byte-identical, and the median time to the first log line is lower by ≥ 0.2 s.
- Then Flash-Next frozen config, C1 prewarm.
  - Arms: start 1 with an empty volume, start 2 with the volume kept, start 3 with no volume.
  - Each start: time to "model loaded", plus request-1 TTFT on the 58-token prompt of N6.
  - Gate for (b): request 1 at start 2 ≤ 0.4x of start 3, and greedy text identical across the three starts.
- If (b) misses its gate, the 7.5 s is not JIT. Then the routed warm-up half of r1 item 9 is the remaining lever.
  Step 0 also tells its future worker which half to build.

## 4. Gates for running and waiting items, from evidence already on disk (no new work)

These are not new ideas but decisions the existing logs already make. They free seats and queue time.
- **Drop r3 item 11 (concurrent draft load) once hygiene is the default.** Its gate is "the per-context timing line
  shows the draft at ≥ 1.5 s". With hygiene on, the whole tail is only 0.87-0.93 s: draft GGUF load + MTP context +
  main context, 4 runs (N8). The draft alone is below 0.9 s, so the gate cannot pass.
- **Shrink r3 item 10 (planner read order) to a test.** Its first class, `cpu_repacked`, is empty on the live path
  (r3-repack step 0). What is left, GPU classes in loader order, then the draft, then `cpu_experts`, is r2-preload's
  `preload_plan` order. Keep the "fails if the loader's context order changes" test in r2-preload, and drop item 10 as
  a work item.
- **r2-preload + r2 item 15:** the 27B warm load is 6.6-7.3 s for 17.7 GB, ~2.5 GB/s. The SYCL `set_tensor` and
  `set_tensor_2d` already pipeline through pinned staging (ggml-sycl.cpp:925-1004). The remaining floor is therefore
  the main thread's memcpy plus page-table setup, not the DMA. That favours r2 item 15's parallel fill, or r1 2(e)'s
  pread path, over more staging slots. Judge them with r2-preload's timing line as planned.
- **r3-statepath's job (0710):** also record short-turn TTFT (item 2 step 0) and the 31K save time. Item 1's gate and
  item 2's step 0 both come from that one job, with no extra GPU minutes.

## Suggested order and seats

1. **Item 3 (a + b):** flags only, one short job, no seat needed. autoengine or the r1-coldstart worker can add it
   next to its io job.
2. **Item 2 step 0** rides on r3-statepath's 0710. If it passes, item 2 goes to the r3-statepath worker as part (d),
   since it is the same code region. Opus medium, C++ scope.
3. **Item 1** once r3-statepath (a) passes. (a) is planner work, for Sonnet medium or any planner owner. (b) is C++
   scope, again for the r3-statepath worker. It narrows r3-spill to Flash-Next.

Combined, as estimates that do not add up and none quotable before its own measurement:
- 27B: return-to-long-chat TTFT 67.5 s → ~2 s; short-turn TTFT ~320 → ~150 ms.
- Flash-Next: first request after a restart −6-7 s (if JIT); short-turn TTFT ~650 → ~300 ms.
- Every start −0.3-0.8 s.
- Decode and prefill speed: unchanged. Quality: unchanged. Item 2 is judged on G2, everything else is an exact state
  copy or identical binaries.
