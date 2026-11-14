# Council r2, member 4 (Opus): planner, defaults, startup and cold start

Read-only pass, 2026-11-14 ~10:40Z. No GPU, no jobs, no containers, no edits outside council/r2. I read
council/r1/VERIFIED-PLAN.md, my own r1 paper, b50-lead.STATUS (last 60 lines), ITERATIONS.md, BACKLOG-ENGINE.md,
the LIVE-TEST-RUNBOOK claim sheet, the r1-coldstart worker's status, the S0/G0 reports in b50-lead.INBOX, the
engine loader/mmap/SYCL upload code on master, ae-plan / ae-launch, and the server logs of 048b, 048c and the
b50-link run arms. I parsed two GGUF headers (metadata only, no weights read).

**Already in flight or decided, so not repeated here:** parallel CPU-expert prewarm plus the cold yardstick
(r1 item 3, worker r1-coldstart), `--load-mode dio` for the 27B (r1 2(e)), routed warm-up plus kernel-cache volume
(r1 item 9), the planner memory model and `cache_ram` (r1 item 13), the `-ub 4096` and op-offload cutoff sweeps
(r1 item 1), whole-file dio or mmap+mlock for Flash-Next (rejected), the S0.4 lock (did not beat prewarm), two-SSD
striping and io_uring (dropped), PLE row prefetch (< 2 %).

## New evidence from existing logs (no new runs)

**1. Most of every cold load is the disk, and the warm floor is known.** The same image and config loaded back to
back (`load_model: loading` → `threadpool init` in server.log):

| model | cold | warm page cache (later arms of the same job) |
|---|---|---|
| 27B, 17.7 GB, -sm tensor | 15.3 s (0511 arm 1), 16.8 s (048c) | **6.5-6.6 s** (0511 nl/legacy2/nl2, 0524 legacy/frozen/frozen-nohead: 6.52-6.65) |
| Flash-Next, main model | 14.7 s (048b, CPU experts 92 % prewarmed) | **4.8-5.7 s** (0512 nl/nl2/legacy: 4.8 / 5.7 / 8.0 under load 12) |
| Flash-Next, MTP draft GGUF (2.78 GB) | **3.7 s** (048b, serial after the main model) | 0.6-0.9 s |

So the disk costs ~9-10 s of the 27B load and ~12-13 s of the Flash-Next load. The rest is a warm floor of
~6.5 s (27B) / ~5 s (Flash-Next) that no disk change touches.

**2. Why the disk part is slow.** Neither frozen config sets `AE_LOAD_HYGIENE`. That means:
- 27B: no lazy ranges, so `llama_mmap` uses `MAP_POPULATE` plus `POSIX_MADV_WILLNEED` on the whole file
  (llama-mmap.cpp:724, 751-753). That is one thread faulting 17.7 GB through the page cache.
- Flash-Next: lazy PLE ranges, so no populate, but WILLNEED on everything except the PLE table.
- The loader then uploads tensor by tensor from the mapping on one thread (llama-model-loader.cpp:1862). The
  SYCL side is already pipelined (4 x 8 MiB pinned staging slots, ggml-sycl.cpp:521, 760, 910-955; split rows packed
  by `set_tensor_2d`, :965). So the loader thread's page faults set the pace.
- Both NVMe devices run `read_ahead_kb = 128` (sysfs, read only). That explains ~1 GB/s cold against the 4.0-4.3 GB/s
  that a pread pool gets.

**3. The 27B leaves its whole file in the page cache.** Without hygiene the 27B's 17.7 GB stays mapped and
populated while it serves. Flash-Next's prewarmed CPU experts (34.6 GB) are unmapped and touched once (inactive),
so they are the first pages reclaimed: 34.6 + 17.7 = 52.3 GB > ~47 GB MemAvailable. Measured effect: Flash-Next run
after a 27B run gave 14.27 @4K vs 19.33 warm (045a vs 045d, -26 %). G0 also saw CPU-expert residency drop
0.97 → 0.90 at every container start.

**4. Hygiene was measured and never adopted.** 0516 (b50-opus-s0, ABAB with lock): `AE_LOAD_HYGIENE=1` gave
**+6 % @4K and 4-7x fewer major faults** (B 18.4 / 18.7 vs A 17.5 / 17.5; faults 0.54M vs 2.3-3.6M). It is built
into the frozen image, but neither frozen.json nor rules.json sets it.

**5. The production launch path is not the measured config.** The router launches through `rust/ae-launch`
(loop.py:183-196 writes `out/configs/<mkey>.json`). `docker_argv` (ae-launch/src/main.rs:71-88) emits only `env`,
`mounts` and `mem_limit_gb`. So the router path is missing four things the harness and claim sheet rely on:
- no `cachectl prewarm`;
- no `--memory-reservation`, `--memory-swappiness`, `--ulimit memlock` (`docker_args`; live_run.py only);
- no `--cache-ram 2048` (rules.measured_best for both models has no `extra_args`, so llama-server's 8 GiB default
  applies; that default is the G0 MemAvailable-drift finding);
- no post-load drop.

  The claim sheet's own numbers: Flash-Next 18.5 @4K warm, **13.51 cold ("stock parity")**.

**6. Page-cache charging.** evalq runs in `user@1000.service/app.slice/evalq.service`, with MemoryHigh/Max
infinity. Containers run in their own docker scope with `--memory 50g`. A page is charged to the cgroup that first
read it, so prewarmed experts are charged to evalq.service, not to the container. This is why S0 saw container
peaks of only 5-15 GB, and why 31g hurt mostly on unprewarmed (cold) starts (0503). It matters for r1 item 13's
cap formula: the cap only governs what the container faults in itself.

**7. The Flash-Next MTP draft GGUF carries its own `output.weight` (Q6_K, 521.5 MB, on GPU1) and `token_embd`
(Q4_K, 357.6 MB, host).** The target has its own (Q5_K 437 MB / IQ4_XS 273 MB, same 2560 x 248320 shape).

---

## 1. Load-order read-ahead of the GPU-bound bytes, overlapped with the container start (Rust only)

**What.** A new `cachectl preload` that reads, with N threads and before or while the container starts, exactly
the bytes the loader will copy to a GPU, in the loader's order:
- the non-CPU classes of the main GGUF (every tensor not in `cpu_experts` / `cpu_lookup` for the plan's
  `--n-cpu-moe`; `class_ranges` already does this split);
- the whole draft GGUF (`--model-draft`), which today loads serially after the main model at ~0.65 GB/s.

The loader's single thread then finds every page cached and runs at its warm floor. r1 item 3 reads the CPU experts.
This item reads the other ~12.5 GB (Flash-Next) / 17.7 GB (27B), and it should run first, because the load waits
on it. The CPU experts are needed only at the first request.

- Orchestration: `preload` (GPU bytes, then draft) and `docker run` start together. The r1-3 CPU-expert prewarm
  follows `preload` on the same pool.
- Pairing: these pages are dead once uploaded, so pair this with item 2 (hygiene drops each tensor's pages right
  after its upload). Without item 2, add `cachectl drop --class gpu,draft` after `/health`. Note that fadvise
  cannot drop pages the server still has mapped, which is exactly the 27B populate case; that is why item 2 comes
  first.

**Expected gain** (from the warm-arm measurements above, with the disk at the measured 4.0-4.3 GB/s pool rate):
- **27B cold load 16.8 s → ~7 s.** 17.7 GB of reading at ~4 GB/s (~4.5 s) overlaps a 6.5 s warm floor.
- **Flash-Next cold load 18.5 s → ~6-7 s.** 12.5 GB (~3 s) overlaps a ~5.5 s floor including the draft.
- Bit-identical output: same bytes, read earlier.
- Versus r1 2(e) dio: this also works for Flash-Next's hybrid layout and the separate draft file, needs no O_DIRECT
  alignment, and has no -sm tensor risk. Keep whichever is faster on the 27B; they don't stack.

**Effort.** S. ~80 lines of Rust plus tests:
- reuse `gguf.rs` (`shard_paths`, `read`) and `class_ranges` (lib.rs:74);
- sort by (shard, offset) and coalesce: the r1-3 `prewarm_plan` can be shared;
- `sys::read_through` per thread.

Plus one start-order change in the launchers (item 4 for the router, `tools/live_run.py` / `ae/c1.py` for the harness).

**Risk.** Low:
- ~3-4 s of full-speed NVMe reads next to Kev, Laya and embeddings, so run it under `ionice -c3` with at most
  8 threads.
- Peak page cache is unchanged versus today, which already reads these bytes, only slower.

**Files.**
- `rust/cachectl/src/lib.rs`: a `preload_plan(gguf, n_cpu_moe, extra_files)` → ordered `Vec<Range>`, with GPU
  classes first in tensor-table order.
- `rust/cachectl/src/bin/cachectl.rs`: a `preload` arm with `--threads`, `--draft`, and json output with secs and
  bytes.
- `rust/ae-plan/src/planner.rs`: emit `start.preload` (class list + draft path) in the config.
- `tools/live_run.py` (around :255 / :864) and `ae/c1.py`: start `preload` together with the container.

**Test that proves it.**
- Unit: `preload_plan` on the real Flash-Next header covers every non-CPU-class tensor byte exactly once, with no
  `*_exps` of layers < ncm and no `per_layer_token_embd` bytes. On the 27B header it covers the whole data section.
- Parser check: load secs come from the existing `load_model: loading` / `threadpool init` / `initializing` lines,
  the same parser as the r1-3 yardstick.
- One evalq job per model, ABAB, `cachectl drop` of the whole file before every run: A = today, B = preload started
  with the container.
- Gate: `loading → initializing` ≤ 0.5x of A in both pairs. Then 8 x 256 greedy tokens identical (27B); Flash-Next
  inside its A/A floor.

## 2. Make the measured load hygiene the default, so a 27B session stops evicting Flash-Next (env + 20 lines)

**What.** Set `AE_LOAD_HYGIENE=1` in both plans. It is already built into the frozen image (llama-model-loader.cpp
:1550, :1863-1866), so this is a rules/planner default, not a code change. It does two things:
- no `MAP_POPULATE` / WILLNEED of the whole file;
- after each GPU tensor's upload, `dontneed_fragment` unmaps and drops its file pages.

For the 27B that removes the 17.7 GB of mapped, populated page cache that today sits on top of Flash-Next's experts
for the whole session (evidence 3). For Flash-Next it drops the 10.1 GB of GPU-tensor pages that otherwise compete
with the CPU experts under the cap.

Add a host-side step for images or configs without the switch: when a model's container exits, run `cachectl drop`
on its GPU-class ranges (now unmapped, so fadvise works).

**Expected gain.**
- **Flash-Next @4K +6 % and 4-7x fewer major faults:** the 0516 ABAB measured exactly this switch, with the lock.
  The no-lock frozen config was never A/B'd with it, so the test below does that.
- **Model switch 27B → Flash-Next:** the experts stay resident through a 27B session. 47 GB available − 34.6 GB
  experts leaves ~12 GB for the 27B's anonymous memory and cache-ram, which fits. Two consequences:
  - the r1-3 prewarm after a switch reads ~0 GB instead of up to 34.6 GB (~9 s after r1-3, 36 s today);
  - the router path (no prewarm, see item 4) avoids the 045a-style -26 % @4K on the first requests after a switch.
- Bit-identical output (the same bytes reach the GPU).

**Effort.** XS for the env (rules.json measured_best env for both models, planner `base_config` env). S for the
exit drop (one cachectl call in live_run's model stop and in item 4's launcher).

**Risk.** Low:
- 27B load without `MAP_POPULATE` turns into fault-driven memcpy at 128 KB readahead and may load slower cold.
  Item 1 removes that, so ship 1 and 2 together or measure load time in the test.
- Flash-Next without the load-time WILLNEED loses its accidental partial prewarm. That matters only where nothing
  prewarms, which is the router path, so item 4 belongs with it.

**Files.**
- `rules.json`: measured_best env for both models.
- `rust/ae-plan/src/planner.rs`: `base_config` env, emitted for every ggml config whose image has the hook.
- Python planner parity.
- `tools/live_run.py`: post-stop drop.
- `state/live/frozen.json`: only at the next freeze, by its owner.

**Test that proves it.**
- (a) Flash-Next C1 ABAB, hygiene 0 vs 1, no lock, drop + prewarm per run. Gate: @4K ≥ +3 % in both pairs or
  faults ≤ 0.5x at equal speed. Inside the A/A floor, smoke ≥ 8.
- (b) Switch sequence, twice per arm:
  1. prewarm Flash-Next experts;
  2. run the 27B (hygiene 0 vs 1) through one ae-speed;
  3. stop it;
  4. record `cachectl residency --class cpu_experts`;
  5. start Flash-Next without a new prewarm and run ae-speed.

  Gate: residency after the 27B ≥ 0.95 with hygiene (vs today's measured drop), and Flash-Next @4K within 3 % of a
  freshly prewarmed run.
- (c) 27B greedy 3 x 512 byte-identical hygiene 0 vs 1, and its load time recorded.

## 3. Cut the warm-load floor: time it, then upload per device in parallel (C++ behind a switch)

**What.** The warm-cache load still takes 6.5 s on the 27B and ~5 s on Flash-Next. After items 1 and 2 that is the
whole load. Three serial costs sit in it, and today nothing logs their split:
- (i) Page-table population: `MAP_POPULATE` on a cached 17.7 GB file is ~4.5 M PTEs on one thread. Item 2 already
  removes this.
- (ii) One loader thread `memcpy`s every byte from the mapping into the pinned staging slots. The meta backend
  walks the devices in turn per segment (ggml-backend-meta.cpp:1508-1570), so GPU0 and GPU1 never fill at the same
  time.
- (iii) Per-tensor ordering: on -sm layer, all of GPU0's tensors come before GPU1's, and GPU1 is the PCIe 4.0 x4 card.

Steps:
- **Step 0:** add an `AE_LOAD_TIMING=1` log line in `load_all_data`: secs in mmap/init_mappings, in the upload loop,
  bytes per device, waits on staging slots. That is ~10 lines and gives the split before any real change.
- **Step 1:** under `AE_LOAD_PARALLEL=1`, partition the upload loop's tensor list by destination device (for meta
  buffers: by simple-tensor j) and run one upload thread per device. Each device already has its own buffer context,
  staging slots and in-order queue, so the threads share no SYCL state. The host-buffer and validation paths stay
  on the main thread.

**Expected gain.** Estimate, to be confirmed by step 0:
- **27B warm load 6.5 s → ~3-3.5 s**, about half the host memcpy and the GPU0/GPU1 overlap, plus (i) via item 2;
- **Flash-Next ~5 s → ~3 s**.

With item 1 the cold load becomes max(disk ~4.5 s, upload ~3.5 s): **27B ~5 s, Flash-Next ~4 s** (from 16.8 / 18.5 s
today). Output is bit-identical. Drop step 1 if step 0 shows the loop is < 50 % of the floor.

**Effort.** Step 0: XS. Step 1: S-M, ~60 lines of C++ in the loader, behind the switch.

**Risk.** Medium-low:
- Two threads calling `ggml_backend_tensor_set` on different devices' buffers. The SYCL buffer set_tensor is
  per-buffer-context with its own staging, but `ggml_sycl_set_device` is thread-local-ish global state. Check it is
  per thread (dpct `select_device` on the calling thread) or take the device's queue explicitly.
- The meta-buffer path splits one tensor across both devices inside one call, so for -sm tensor the split must
  happen at the meta level (j loop → two threads). Rows go to disjoint destinations, so there is no data race.

**Files.**
- `engine/llama/src/llama-model-loader.cpp`: `load_all_data` (:1673; the mmap branch :1820-1866), with the timing and
  the per-device partition.
- `ggml/src/ggml-backend-meta.cpp`: `ggml_backend_meta_buffer_set_tensor` (:1508), with an optional parallel j loop
  under the same switch.
- `ggml/src/ggml-sycl/ggml-sycl.cpp`: `ggml_backend_sycl_buffer_set_tensor` (:910). Make sure the device is selected
  on the calling thread.

**Test that proves it.**
- Step 0 alone, in any evalq job that is running anyway: the split for both models, warm and cold.
- Step 1: a tensor-checksum test that loads a small multi-device model (or the 27B in the job) with switch 0/1, then
  reads every GPU tensor back with `tensor_get` and compares hashes. It must be identical.
- Warm ABAB (no drop, so the disk is out of the picture). Gate: `loading → initializing` ≤ 0.65x in both pairs.
- 27B greedy 3 x 512 byte-identical.

## 4. Router launch parity: `ae-launch` runs the plan's start sequence (Rust)

**What.** Production serves through the router → `bin/ae-launch` → `docker run`, and that path is not the
configuration the claim sheet measured (evidence 5). Move the cold-start sequence from the Python harness into the
plan and the Rust launcher, so every launch, harness or router, does the same thing.

The planner emits a `start` block: `preload` (item 1), `prewarm` (r1-3 class list + rank file), `hygiene` (item 2),
`docker_args`, `cache_ram_mib`, `drop_on_exit`. ae-launch then:
- (a) spawns a detached, `ionice -c3` cachectl helper for preload → prewarm. It is a double-fork, so `exec docker`
  keeps the router owning the container process, as today.
- (b) emits `docker_args` and `--cache-ram`;
- (c) execs docker as now.

The exit drop runs in the router's stop hook, or as a helper that waits on the container name with a deadline.
A config without a `start` block gives today's argv byte for byte, so `tests/test_rust_launch.py` stays green.

**Expected gain.**
- Production Flash-Next after a (re)start: from the claim sheet's **cold 13.5 t/s @4K** to the **warm 18.5**
  (+37 %), reached ~10-15 s after start instead of whenever random faults happen to fill 34.6 GB. Combined with
  item 2, a 27B → Flash-Next switch needs almost no re-read.
- **No 9-10 GB MemAvailable drift** from the 8 GiB `--cache-ram` default on either model (the G0 watchdog trip),
  because measured_best has no `extra_args`. This overlaps r1 item 13's `cache_ram_mib`; whichever lands first
  carries it, and ae-launch must emit it either way.
- No speed or quality change for the harness: it already does all of this by hand.

**Effort.** S-M:
- ae-launch ~80 lines (spawn helper, two new argv pieces);
- planner ~30 lines;
- loop.py `out/configs` writer passes the block through;
- tests.

**Risk.** Low-medium, and it is the production path:
- The helper must never block or fail the launch. A cachectl failure is logged and ignored; the hard deadline is
  120 s.
- `--ulimit memlock=-1` and `--memory-reservation` are docker options on our own container only (no host change).
- The router belongs to the other session's agent-router. Coordinate the change through agents/inbox.md: the
  argv change is opt-in per config, and ae-launch lives in this repo.

**Files.**
- `rust/ae-launch/src/main.rs`: `docker_argv` (:71-88, add `docker_args`, `cache_ram`), `main` (:91-110, helper
  spawn before `exec`).
- `rust/ae-plan/src/planner.rs`: `base_config` (:46) / `measured_best_variant` (:949) carry the `start` block.
- `ae/loop.py` (:183-196): the config writer.
- `rules.json` measured_best for both models: `cache_ram_mib`, `docker_args`, `start`.
- `tests/test_rust_launch.py`: new byte-for-byte cases with and without `start`.

**Test that proves it.**
- Rust and Python: argv identical to today for configs without `start`, and equal to live_run's frozen argv for
  the frozen configs with `start`. This is a golden test against `state/live/frozen.json`, so a hand-edited freeze
  and the plan can no longer drift apart, the class of the 4e237d0 bug.
- One evalq job through `bin/ae-launch` (not live_run), Flash-Next from a dropped cache. Gate: time from launch to
  @4K ≥ 17.5 t/s ≤ 30 s, against today's cold 13.5. Record `MemAvailable` min (≥ 18 GB rule) and the helper's
  exit status.

## 5. Flash-Next draft borrows the target's output head and embedding (memory on the tight card)

**What.** The separate MTP draft GGUF ships its own `output.weight` (Q6_K, 521.5 MB) and `token_embd` (Q4_K,
357.6 MB) with the same 2560 x 248320 shape as the target's (evidence 7). With `-sm layer` the draft and the
target's output both sit on GPU1, which has 1.0 GiB headroom at 128K and is where the hot-pin run failed (045b).

Under `AE_DRAFT_BORROW=1`:
- the draft loader skips those two tensors (`TENSOR_NOT_REQUIRED`, not read);
- after the draft loads, a fork-only `llama_model_ae_borrow_io(draft, target)` points the draft's `output` /
  `tok_embd` at the target's tensors, if the shape matches and the target's output buffer is on the draft's output
  device;
- otherwise it reloads normally (fallback).

Verify uses the target exactly as today, so final tokens are unchanged by construction. Only draft acceptance can
move, because the draft head becomes the target's Q5_K instead of its own Q6_K.

**Expected gain.** Memory first, speed only through the planner:
- **-0.49 GiB VRAM on GPU1** (half its 128K headroom);
- -0.36 GB host page cache;
- -0.88 GB read at every load (~0.2 s after item 1, ~0.9 s today).

The planner can spend the GPU1 room on a larger chat context cap or on part of a hot-expert pin. I don't claim a
decode gain.

Interaction with r1 item 1(d), the draft vocab trim (`LLAMA_MTP_DRAFT_VOCAB`, llama-model.cpp:2175): if the trim
ships, it builds its own 98,304-row head (~206 MB), so borrowing then saves only that plus the embedding. Gate this
item on 1(d)'s result, and if the trim ships, build the trimmed head from the target's output.

**Effort.** M (~70 lines of C++: loader skip, borrow API, the call in common/speculative.cpp where the draft is
loaded, and the trim interplay).

**Risk.** Medium:
- Tensor lifetime across two `llama_model`s: the target must outlive the draft. Check the teardown order in
  `common_init_result` / server shutdown.
- The draft context's scheduler must accept a tensor whose buffer belongs to another model. Same device and same
  buffer type are required; otherwise fall back.

**Files.**
- `engine/llama/src/llama-model.cpp`: draft tensor creation for `output` / `token_embd` under the switch.
- `include/llama.h` + `src/llama-model.cpp`: `llama_model_ae_borrow_io`.
- `common/speculative.cpp`: the draft-model load path, with "loading draft model" logged at
  `common_speculative_init_result`.
- `rust/ae-plan/src/planner.rs` `draft_device` (:106): emit the env only when the draft's output device equals the
  target's.

**Test that proves it.**
- Server log "model buffer size" for the draft on SYCL1 drops by ≥ 0.45 GiB.
- Flash-Next C1 ABAB borrow 0/1: decode within ±2 %, draft acceptance within -0.02 on prose and on a code prompt,
  quality inside the A/A floor, smoke ≥ 8, needle @32K.
- fit128k on Flash-Next shows GPU1 headroom ≥ 1.45 GiB.

---

## Suggested order and seats

1. **Item 2(a, c) plus item 3 step 0:** env-only and a 10-line timer. One Flash-Next C1 ABAB and one 27B job,
   Opus medium (or the r1-coldstart worker once its item 3 is merged, since it owns the same files).
2. **Item 1:** Rust only. Build it in the r1-coldstart worktree after item 3 merges, because it shares `prewarm_plan`
   and the launcher start-order change.
3. **Item 4:** after 1 and 2, so the router gets the finished sequence. Opus medium; tell agent-router via
   agents/inbox.md before the argv change lands.
4. **Item 3 step 1:** only if step 0 shows the upload loop is ≥ 50 % of the warm floor.
5. **Item 5:** after r1 item 1(d).

**Combined target:**
- cold model switch to Flash-Next: today ~60 s to first useful token (prewarm 36 s + load 18.5 s + first request),
  ~20 s after r1 items 3 and 9, **~10 s** with items 1-3 here;
- 27B: 16.8 s load → **~5 s**;
- production (router) Flash-Next decode from cold 13.5 to warm 18.5 t/s.

All changes are bit-identical by construction except item 5, where only draft acceptance can move.

## Notes for other items (no new work)

- **r1 item 13 (planner memory model):** prewarmed pages are charged to evalq.service (or whoever runs cachectl),
  not to the container (evidence 6). The `--memory` cap therefore governs only pages the container faults itself,
  and its right size depends on whether a prewarm ran. Model both cases, and test 31g + prewarm vs 50g + prewarm
  before keeping 50g as the rule.
- **r1 item 2(e) (`--load-mode dio` on the 27B):** compare it against item 1 + item 2 here, not against today.
  Both remove the page-cache sweep; item 1 + 2 also cover Flash-Next.
- **r1-coldstart:** its parser should also record the draft-model load (`loading draft model` → `initializing`,
  3.7 s cold in 048b). It is a separate, serial term.
