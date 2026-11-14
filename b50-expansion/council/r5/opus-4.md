# Council r5, member 4 (Opus): planner, defaults, startup and cold start

Pass of 2026-11-14, finished ~20:40Z. Read-only. I used no GPU, started no containers and queued no evalq jobs, and I
wrote nothing outside `council/r5/`. I ran three read-only commands:
- the master `ae-plan` binary (`/srv/noevia-models/cargo-targets/autoengine/release/ae-plan`, built 19:37Z) in `plan` and
  `predict` mode, without `--save`, using a sysfs probe;
- `docker image inspect` (metadata only);
- `ae/gguf.py` header reads of the two model files.

**What I read.**
- Plans and status: r4 VERIFIED-PLAN, my r4 paper, the r1-r3 plans (item lists), b50-lead.STATUS (last 60 lines),
  ITERATIONS.md to 19:40Z, BACKLOG-ENGINE.md, the LIVE-TEST-RUNBOOK claim sheet, and the status files of r1-coldstart,
  r1-flagsweep-fn, r2-preload, r2-hygiene, r3-statepath, r3-spill and autoengine.
- Code on master 7b6fd873:
  - `rust/ae-plan/src/planner.rs` (`base_config`, `measured_best_variant`, `plan`);
  - `ae/planner.py`, `ae/bench.py`, `tools/live_run.py`;
  - `engine/llama`: `src/llama-mmap.cpp`, `src/llama-model-loader.cpp`, `common/common.cpp` (warm-up),
    `src/llama-context.cpp` (`set_warmup`) and `tools/server/server-context.cpp` (slot pick, `prompt_save`).
- Logs already on disk, 51 server logs in all:
  - `state/hygiene/{ab,ab2,seq}`: 16 runs (12 Flash-Next, 4 27B);
  - `state/topkmask/{ab,ab2}`: 10 runs;
  - `state/demoq`: 13 27B and 4 Flash-Next logs;
  - `state/cache-check`.

**Not repeated** (in flight, accepted or rejected):
- r4 items 1-12;
- r1-coldstart (parallel prewarm);
- r2-preload (GPU bytes read ahead; r2 item 15 parallel upload);
- r1 2(e) `dio`;
- r1 item 9 (routed warm-up);
- r1 item 13 (planner memory model, the 31 GB cap);
- r2 item 13 (router launch parity);
- r3 items 2, 10, 11 and 13;
- r1 1(a) (op-offload threshold);
- r3 item 4 (Flash-Next layout, `--spec-draft-device`);
- backend sampling under tensor split (r1/r3 opus-1);
- the RAM expert cache and `--no-mmap` (S0.4, PORT-CANDIDATES).

## New evidence (all from existing logs, code or a read-only planner run)

| # | Finding | Evidence |
|---|---|---|
| E1 | **Load hygiene already removed most of Flash-Next's first-request cost.** The 58-token request 1 takes **2.72-3.06 s with hygiene on** (7 of 8 runs; the 8th took 6.87 s at residency 0.734). It takes **8.11-12.50 s with hygiene off** (6 of 6). The 49-token request 2 takes 1.33-1.57 s on, 1.73-2.71 s off. So request 1's extra cost is now **~1.4-1.7 s**, not the 7.5-8.4 s that r4 item 1(b) and r1 item 9 were sized on. | `state/hygiene/{ab,ab2,seq}/*/server.log`, "prompt eval time", first three requests |
| E2 | **27B warm vs cold load.** Without hygiene, back-to-back 27B starts load the weights (loading model -> threadpool init) in **6.55-7.32 s** (10 runs, `load_s` 9.1-12.1). The first start of each sequence takes **17.25-18.29 s** (3 runs, `load_s` 21.2-21.3). Hygiene (planner default for both models since 3ab8509d) calls `posix_fadvise(DONTNEED)` on every GPU-uploaded tensor (llama-model-loader.cpp:1863, llama-mmap.cpp:837-846). So **every 27B restart is now a cold load.** No run has measured a hygiene-on 27B -> 27B restart: r2-hygiene's (c) compared cold to cold. | `state/demoq/27b-*.json` + server logs; code |
| E3 | **The planner drops measured_best for any context above the measured one.** `measured_best_variant` returns `None` when `c < ctx` (planner.rs:964; ae/planner.py:652). Both entries were measured at ctx 32768. The live configs run at 135168 (27B) and 65536 (Flash-Next). From the master binary: **27B at ctx 32768 -> `ae-llama-iq4ro/measured-best` (25.94); at 32769, 65536 and 131072 -> `ae-llama/tensor+mtp`** on image 5d5b093-hotx, with none of the IQ4 switches (predicted 22.0). **Flash-Next at 65536 and 135168 -> `upstream/tiered`**: stock upstream image, ncm 35, `-ts 79,19`, no draft head, 31 GB cap, physics prediction 103.8 t/s. | `ae-plan plan ... --ctx N --no-reference`, candidates[1] (role best-predicted) |
| E4 | **The planner's own fit accepts the measured configs at longer contexts**, with one exception. `ae-plan predict` on the measured_best config with ctx raised: 27B fits at 65536 and 135168; Flash-Next fits at 65536 but fails at 135168 by **0.17 GiB** ("gpu1 needs 14.33 GiB > usable 14.16 GiB"). Job 0513 loaded that layout at 135168 with 1.0 GiB to spare, and the top-k mask (merged, off by default) frees another 584 MiB on GPU1. | `ae-plan predict`; ITERATIONS 03:50Z, 15:27Z |
| E5 | **The harness polls `/health` every 3 s (`ae/bench.py:95`) or every 5 s (`tools/live_run.py:789`).** `load_s` lands on a 3 s grid (9.0/9.1, 12.0/12.1, 18.0, 21.0-21.3, 33.1). A start that is ready at 16.9 s is recorded as 18.0 s. | json `load_s` vs the server log's "model loaded" |
| E6 | **The 27B has no first-request cost** (its plan has warm-up on). Request 1 of 6 tokens takes 317-362 ms, the same as later requests (318-347 ms). | demoq ro-on/ro-off/ms-best |
| E7 | **Every new, unrelated 27B chat waits 360-413 ms (8 of 8) between "selected slot by LRU" and "processing task"** for 524-546-token states. That wait is `prompt_save` + `prompt_load` on the new task's path (server-context.cpp:1904-1914). Flash-Next waits 43-195 ms (median ~85) for states of up to 3.7K tokens. The 27B's tensor-split state readback is the slow part. | hygiene seq logs (no `--cache-ram`, so the 8192 default) |
| E8 | Side observations, no item of their own. (a) 27B 71-token prompts take 1.03-2.04 s, but 76-token prompts take 0.55-0.66 s and prompts of 35 tokens or fewer ~0.33 s: unexplained, probably the batch split. (b) The 0.15-3.4 s process-start-to-first-log-line time does not follow image changes or GPU idle gaps (26 runs, gaps 18-7334 s). (c) The image sets `OCL_ICD_FILENAMES=libintelocl.so`, the CPU OpenCL runtime, which supports r4 item 1(a)'s reading. | demoq; hygiene + topkmask json `t_start`/`t_end`; image env |

---

## 1. Planner: keep measured_best at longer contexts, and stop the physics path from outranking it (Rust + Python)

**What.** Three small changes to the same function, plus parity.
- (a) **Raise the context instead of dropping the measured config.** In `measured_best_variant`, when `c < ctx`, copy the
  measured config with `ctx = requested` and run `placement()`. Keep it if:
  - the fit passes; or
  - a learned fit row (new rules fact `measured_fit[model_key]`) shows this config, ignoring ctx, loaded at a context
    `>= ctx`.

  Label it `<image>/measured-best@<c>`. Its prediction keeps the measured tg/pp. A long-context speed row such as
  fit128k's 13.1 / 10.1 t/s goes beside it as `measured.tg_128k` when one exists. If neither test passes, return `None`
  as today.
- (b) **Sanity rank.** When a model has a measured_best, mark every enumerated variant `ranked_below` (the field already
  exists) if its physics tg is above 1.5x the measured tg of the same model and it has no measurement of its own.
  Flash-Next's `upstream/tiered` at 103.8 t/s against a measured 18.1 is the case (E3). Today, with no measured_best,
  that variant becomes the best-predicted candidate.
- (c) **Answer to "one build fits all".** The evidence says one image buys almost no start-up time: the slow-start
  cluster does not follow image changes (E8b), and only the ~300 MB `libggml-sycl.so` differs between images. What it
  does buy is plans that stay current. Today each measured_best pins a branch image (27B `caa0608-iq4ro`, Flash-Next
  `51da580-live`), so features merged later never reach the plan.

  The change: a measured_best row may name `ae-llama-master` plus the switch set it needs. The planner resolves that
  to the master image whenever that image carries those switches. The row is promoted with an identity record instead of
  a fresh A/B:
  - 27B: 0553 already shows master ad04263 bit-identical to the measured env on G2, 8 of 8.
  - Flash-Next: once r4 item 2's identity gate exists.

**Expected gain.** These figures are for any launch that goes through the plan above 32K. That covers the router path
of r2 item 13, `ae-launch` and long-context `ae iterate` runs; the live window uses `frozen.json` and is not affected.
- 27B @ 128K plan: from the old-image physics pick (that config class measured 21.6-22.4 @4K, 041a/048a) to the measured
  config (26.06 @4K): **about +16-20 % decode**, and the prefill switches too.
- Flash-Next @ 64K plan: from a stock-image tiered config with no draft head under a 31 GB cap (stock Flash-Next
  measured 13.2-13.5 cold) to the measured layout (18.5 @4K warm): **about +35-40 %**.
- No change at ctx <= 32768.
- **It blocks r2 item 13**: the production contexts are exactly the ones that lose measured_best today.

**Effort.** S: about 60 lines of Rust and the same in Python, plus tests.

**Risk.** Low.
- A raised context changes only the KV size. The fit check, or a measured fit row, keeps it honest.
- The Flash-Next 135168 case depends on the learned row (E4's 0.17 GiB gap); it is not a guess.
- (c) changes which image a plan names, so it ships only with the identity record per model.

**Files.**
- `rust/ae-plan/src/planner.rs`: `measured_best_variant` (:951-993) and `plan` (:1013, the `ranked_below` sort at
  :1023).
- `rust/ae-plan/src/rules.rs`: `measured_fit` and `measured_best.requires`.
- `ae/planner.py`: `measured_best_variant` (:635-679), `plan` (:680).
- `rules.json`: `measured_fit` rows from 0513, the 27B at 135168 and Flash-Next at 135168, each with its image.
- `tests/test_rust_plan.py`, plus Rust unit tests in `planner.rs`.
- Coordinate the merge order with r4 item 4 (plancache), which edits `base_config` in the same file.

**Tests that prove it.**
- Golden tests on the real headers:
  - the 27B at ctx 32769, 65536 and 131072 gives `measured-best@32768` with the iq4ro env (`IQ4_REORDER=1`,
    `IQ4NL_NCOLS=1`, hygiene);
  - Flash-Next at 65536 gives ncm 42, `-ts 26,22`, MTP n=2, 50 GB, through the fit;
  - Flash-Next at 135168 gives the same config through the `measured_fit` row;
  - a synthetic config that fits at 32K but not at 128K, with no row, still returns `None`.
- **Live-config parity test.** The plan's argv at the live contexts, through `ae-launch --print`, equals `frozen.json`'s
  flags except image and ctx. Any gap is printed.
- Ranking test: Flash-Next at 65536 never names `upstream/tiered` as best-predicted.
- The Python/Rust parity suite.
- GPU check: **none needed for (a) and (b).** Optionally, one `tools/fit128k.py` load of the plan output for each model
  (<= 30 min) to refresh the rows on the current image.

## 2. Hygiene that keeps pages until pressure: `AE_LOAD_HYGIENE=2` marks pages cold instead of dropping them (C++ wiring, switch off)

**Gate.** r2-preload's 27B job (0612) has its verdict.
- Build this only if a preloaded **cold** 27B load is still >= 2 s slower than the **warm** no-hygiene load (6.6-7.3 s
  weights, E2).
- If r2-preload's cold load already reaches about 7 s, drop this item: the page cache no longer matters for the 27B.

**What.** Hygiene drops each GPU tensor's file pages for a good reason. Without it, a 27B session evicts Flash-Next's
CPU experts (residency 0.964 -> 0.037 / 0.0 with hygiene off, 0566). The cost is that every 27B restart reads 17.7 GB
from the drive again (E2).
- `madvise(MADV_COLD)` gives both. On this kernel (7.0, MGLRU on, `lru_gen/enabled` 0x0007), the pages stay cached while
  RAM is free and are the first to go under pressure, before the older but more used expert pages.
- New mode 2 in `dontneed_fragment`: `MADV_COLD`, then `MADV_DONTNEED` (unmap, so RSS falls as today), and no
  `posix_fadvise(DONTNEED)`.
- Mode 1 stays as it is. Mode 2 is the planner default only if it ships.
- Do **not** use whole-file `POSIX_FADV_NOREUSE`. It would also stop Flash-Next's CPU-expert pages, which share the same
  shard files, from being counted as recently used.

**Expected gain.**
- 27B restart while RAM is free: weights **15-18 s -> about 7 s (-8 to -11 s)**, the measured warm/cold gap (E2).
- Flash-Next: its dense, GPU-expert and draft bytes (about 10-13 GB) stay cached across restarts too. -2 to -4 s is my
  estimate, unmeasured.
- About 17.7 GB less drive reading per 27B restart. Every 27B ABAB arm and every live switch back to the 27B gets the
  same saving.
- Output: identical (the same bytes reach the GPU).

**Effort.** XS. About 20 lines of C++ wiring plus env parsing; Rust and Python only for the planner value.

**Risk.** Low to medium, and the residency gate decides it.
- If MGLRU does not demote `MADV_COLD` file folios ahead of the experts, Flash-Next residency after a 27B session drops
  towards the hyg0 numbers, and the item fails.
- Page cache is reclaimable and counts in MemAvailable, so the 18 GB rule (unreclaimable memory) is unaffected.

**Files.**
- `src/llama-mmap.cpp`: `dontneed_fragment` (:819-850), mode argument, or a `cold_fragment` sibling.
- `src/llama-model-loader.cpp`: :1863, which picks the mode from `AE_LOAD_HYGIENE`; and :1550, where mode 2 keeps
  "no MAP_POPULATE".
- `rust/ae-plan/src/planner.rs` `base_config` (:48) plus `ae/planner.py`: the env value.
- `rust/cachectl` needs no change: its `residency --class` already reports what the test needs.

**Tests that prove it.**
- New CPU-only test `tests/test-mmap-hygiene.cpp`:
  - map a 256 MiB temp file, read it through the mapping, apply mode 1 or mode 2, unmap, then measure `mincore` through
    a fresh mapping;
  - mode 1 gives <= 1 % resident, mode 2 >= 99 %, and mode 2's RSS after the unmap equals mode 1's.
- GPU check: **one job, <= 40 min**, shaped like 0566. Arms hyg1 and hyg2, interleaved twice. Each arm runs 27B ->
  27B -> Flash-Next (no prewarm), and records:
  - the second 27B "loading model -> threadpool init" time;
  - Flash-Next `cpu_experts` residency before and after the 27B pair;
  - Flash-Next no-prewarm @4K;
  - MemAvailable minimum and major faults;
  - greedy 3 x 512 identity on the 27B.
- Ship:
  - second 27B load <= 0.6x hyg1's in both rounds;
  - Flash-Next residency >= 0.95 and within 0.01 of hyg1;
  - MemAvailable never below 18 GB;
  - 27B greedy byte-identical.

## 3. Readiness detected in 0.25 s, not on a 3-5 s poll (Python harness and launcher, no engine change)

**What.**
- `ae/bench.py` `wait_healthy` (:81-95): poll `/health` every 0.25 s for the first 120 s, then every 2 s. Keep the
  deadline and the 60 s "waiting for health" watchdog line.
- `tools/live_run.py` `wait_healthy` (:773-790): poll HTTP every 0.25 s, and keep `live_state()` (a `docker inspect`)
  and `check_abort()` at their current 5 s interval with a separate timer, so docker and the watchdog see no extra load.
- Record `t_ready_log` too, the time of the server's "model loaded" line (both scripts already read the log). The
  difference between the two times then shows any remaining slack.

**Expected gain.**
- Average -1.5 s per bench or evalq start (half of 3 s), and -2.5 s per `live_run` start (half of 5 s).
- That covers every C1 arm, every A/B arm and each live-window model start. Flash-Next C1 jobs start 4-6 servers each.
- `load_s` resolution improves from 3 s to 0.25 s. r2-preload's and item 2's load gates then become readable from
  `load_s` and not only from the server log.
- No effect on the engine itself.

**Effort.** XS. About 15 lines in two files, plus tests.

**Risk.** Very low. At 4 requests per second, an HTTP GET to the loopback port is negligible. The deadline rule ("every
wait loop has a deadline") stays as it is.

**Tests that prove it.**
- A unit test with a fake HTTP server that turns healthy at 1.1 s: `wait_healthy` returns in <= 1.35 s, the timeout
  path still raises at the deadline, and the watchdog line still prints at 60 s.
- A `live_run` test with mocked `live_state`: one docker inspect per 5 s at most while HTTP polls at 0.25 s; an abort
  raised mid-wait still restores.
- No GPU job: the next queued jobs show `load_s` on a 0.25 s grid.

---

## Corrections to accepted items (from E1, E2, E6, E7; no new work)

- **r4 item 1(b), the persistent kernel cache: re-base its ship rule.** The rule "request 1 at the kept-volume start
  <= 0.4x of the no-volume start" was sized on 9-10 s first requests. With hygiene on, request 1 is 2.7-3.1 s, and 0.4x
  of that (1.1-1.2 s) is below what a 49-56-token request costs on any start (1.33-1.57 s). So the rule cannot pass.
  - New rule: (request 1 - request 2) at the kept-volume start <= 0.4x of the same difference at the no-volume start,
    measured on the same 58/49-token pair.
  - Expected gain now <= 1.5 s, not 6-7 s.
  - Part (a) is unchanged. E8b also says the start-up clusters are not tied to the image, so its interleaved
    same-image arms are the right design.
- **r1 item 9 (routed warm-up): Flash-Next only, budget <= 1.5 s.** The 27B has no first-request cost with warm-up on
  (E6). Before any warm-up code, try one flags-only cell: Flash-Next with `no_warmup=false`. Its 2-token warm-up runs
  every expert once (llama-graph.cpp:1570), reading the prewarmed CPU experts once from page cache. It builds no shape
  of 32 tokens or more, so it can only remove the first-touch part. If request 1's extra cost stays above 1 s, the
  routed warm-up is still worth building.
- **r2-preload's gate (job 0612): add the hygiene-on 27B -> 27B case.** Judge "cold <= 0.5x" against the cold
  number, and report the second start as well. With hygiene the default, the second start is the case users hit, and
  item 2 above depends on that number.
- **r4 item 5(e), idle-time cache save: bigger than its 31K case.** Every new, unrelated 27B chat waits 360-413 ms
  (E7) for a ~0.5K state, not only when returning to a long chat. Flash-Next waits ~85 ms. With r3-statepath (a) and
  item 5(e), most of those ~0.4 s on the 27B should leave the TTFT path. Give 5(e) a second measurement: TTFT of a new
  chat after an unrelated one, switch 0 vs 1.
- **r4 item 5 step 0** (the `-lv 4` turns in job 0710): add one 71-token and one 76-token prompt (E8a). At `-lv 4` the
  batch split shows whether the 1.0-2.0 s case is a split above `GGML_SYCL_FG_MAX_N` = 64.

## Suggested order and seats

1. **Item 1.** Rust/Python, no GPU. Opus medium, or Sonnet medium from this brief. Worktree `autoengine-r5-planctx`.
   It can share the worker with r4 item 4 (same file). Do it before r2 item 13 starts.
2. **Item 3.** XS, Sonnet medium or Haiku. Any harness owner; autoengine owns `ae/bench.py`.
3. **Item 2.** Only after r2-preload's 0612 verdict meets its gate. Opus medium, C++ scope (wiring under a switch).
   One <= 40 min GPU job.
4. **The corrections** go to the owners of r4 item 1 (r1-coldstart or autoengine), r1 item 9 (no seat), r2-preload
   and r3-statepath (job 0710).

These are single-item estimates; they do not add up, and none may be quoted before its own measurement.
- Planner-driven long-context launches: 27B about +16-20 %, Flash-Next about +35-40 %.
- 27B restart: -8 to -11 s, if preload leaves a gap.
- Every server start: -1.5 to -2.5 s.
- Flash-Next first request: <= 1.5 s left to win, not 7 s.
- Decode and prefill kernels: unchanged. Quality: unchanged. Items 1 and 3 do not touch the engine, and item 2 delivers
  the same bytes.
