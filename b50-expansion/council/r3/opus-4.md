# Council r3, member 4 (Opus): planner, defaults, startup and cold start

Pass of 2026-11-14 10:56-11:15Z. No GPU, no containers, no evalq jobs. I read council/r2/VERIFIED-PLAN.md, r2/opus-4.md,
r1/VERIFIED-PLAN.md, b50-lead.STATUS (last 60 lines), ITERATIONS.md, BACKLOG-ENGINE.md and the LIVE-TEST-RUNBOOK claim
sheet. I also read the r1-coldstart / r2-preload / r2-hygiene status files and the r2-preload commit 62ddd1e. In the
master tree (autoengine/engine/llama) I read the loader, mmap, CPU repack, fit and speculative code. Logs used: 048a/b/c
and the four 0522 ABAB arms.

I parsed the Flash-Next GGUF headers (metadata only). I ran four small CPU-only microbenchmarks through `~/bin/devrun`,
each a few seconds, with host load 22-26 at the time, so the numbers are pessimistic. Sources and inputs are in
`council/r3/opus-4-scratch/`. The only page-cache change was a 512 MiB scratch file of my own, now deleted.

**Not repeated (already in flight or decided):**
- r1: parallel prewarm (item 3), routed warm-up and kernel cache (9), planner memory model (13), 27B `dio` (2(e)).
- r2: GPU-byte preload (4), hygiene default (2), load timing and parallel per-device upload (3 step 0, 15), launch
  parity (13), draft borrow (held).
- Per-type CPU-expert placement: S1.4 plus r1 item 8.
- Already dropped: two-SSD striping, io_uring, `--no-repack` (held).

## What I measured (new evidence)

| # | Finding | Evidence |
|---|---|---|
| E1 | Flash-Next repacks **13 IQ4_NL `ffn_down_exps` tensors (5.71 GiB, 450 MiB each, [640, 2560, 512])** into anonymous memory at every load, **on one thread**, reading them through the mmap. On this AVX2 CPU (no AVX-512) the repack set is exactly IQ4_NL, Q4_0, Q4_K and MXFP4 with `ne[1] % 8 == 0`. Of the Flash-Next CPU experts only these 13 qualify. | Header parse (`opus-4-scratch/flashnext-iq4nl-cpu.txt`); repack.cpp:4031-4060 (the loop), :5155 (`set_tensor` calls `repack` inline); loader :1357 (overrides to CPU take the extra buffer types); `lscpu` |
| E2 | The repack happens **first** in the load. Contexts load in buffer-type name order: `CPU` < `CPU_REPACK` < `SYCL0` < `SYCL1`, lazy last. | llama-model-loader.h:186-191 (`ctx_key_comparator`, strcmp of buft names); llama-model.cpp:2246 (ctx loop) |
| E3 | **The single-thread repack takes about 3.1 s warm (1.84-1.88 GiB/s). With 8 threads it takes 0.77 s (7.4 GiB/s), with 16 threads 0.62 s.** The output checksum is identical in all variants. The measured Flash-Next warm main-model load is 4.8-5.7 s (r2 evidence 1), so the repack is **~55-65 % of the Flash-Next warm floor**, not the GPU upload. | `repack_bench.cpp`: the repack.cpp loop copied verbatim, source = fresh read-only mmap of the real GGUF ranges (page-cache warm), destination = `posix_memalign` like `ggml_aligned_malloc` |
| E4 | r2's preload excludes these bytes: `preload_plan` skips every `CpuExperts` tensor (r2-preload 62ddd1e, lib.rs). r2 item 2 plans to make prewarm skip a new `cpu_repacked` class too. **After both land, nothing reads the 5.71 GiB ahead,** and the loader faults it in on one thread, first, at the 128 KiB-readahead rate (~1 GB/s, r2 evidence 2): roughly 5-6 s of every cold Flash-Next load. | code read; r2 VERIFIED-PLAN items 2 and 4 |
| E5 | On this kernel (7.0, `THP enabled=[madvise]`, `CONFIG_READ_ONLY_THP_FOR_FS` off) and ext4, **a read-only file mapping with `MADV_HUGEPAGE` gets 2 MiB page-cache folios mapped by PMD: 410-450 of 512 MiB.** Faulting it in on one thread from cold went **0.49-0.54 → 0.99-1.54 GB/s** (root disk; the models NVMe is untested). | `thp_probe.cpp`, 4 runs; it dropped only its own file's pages |
| E6 | **2 MiB mappings do not speed up warm streaming reads of expert-sized slices** (676 KiB, 1/8/16 threads: 4K 21-59 GB/s vs PMD 19-59 GB/s, equal within noise). So THP is a cold-fault lever, not a decode lever. Do not claim decode gains from it. THP on the *anonymous* repack buffer was slower single-threaded (1.05 vs 1.88 GiB/s), so keep it off there. | `tlb_bench.cpp`, `repack_bench.cpp` |
| E7 | The override loop builds a `std::regex` per tensor x pattern (loader :1355). On Flash-Next's real 1,224 tensor names and the 42 `--n-cpu-moe` patterns, that is 48,825 constructions: **94-100 ms**, against 13-14 ms when compiled once. Real, but small. | `regex_bench.cpp` |
| E8 | `-fit` is on by default (common.h:505). For Flash-Next (`-sm layer`, MTP draft) it runs a no-alloc dry load plus a context for the main model and again for the draft (fit.cpp:71-80, :300-330, :350-353). Only then does it hit "n_gpu_layers already set by user" (:551) and change nothing. Bound from the 048b log: the 0.856 → 1.388 s window (fit + metadata + first tensors), so **≤ 0.5 s**. The 27B aborts at once (`SPLIT_MODE_TENSOR`, :268). | code read; 048b server.log |
| E9 | The Flash-Next draft GGUF loads serially after the main model and its context. Per C1 arm in 0522 (`threadpool init` → `initializing`): **1.97 / 2.87 / 2.13 / 1.94 s**, and 3.78 s in 048b. Harness "healthy" minus in-log "model loaded" is 1-3 s (docker plus poll). | 0522 arm server.logs and json `load_s` |

---

## 1. Repack the CPU experts in parallel, off the critical path, and preload them first (Flash-Next)

**What.** Three parts, all on the 13 `CPU_REPACK` tensors of E1:
- (a) **Parallel repack.** In `load_all_data`, the `set_tensor` calls for tensors whose buffer type is `CPU_REPACK`
  go to up to N worker threads (`AE_LOAD_REPACK_THREADS`, default unset = today). One tensor per task: the tensors
  share no destination bytes and only read the mapping, so no ggml change is needed. Size accounting, the progress
  callback and r2-hygiene's post-copy `dontneed_fragment` run when each task completes.
- (b) **Overlap.** Start these tasks at the `CPU_REPACK` context, but don't join them until after the `SYCL0` and
  `SYCL1` contexts have uploaded (llama-model.cpp:2246 loop). The repack then runs while the main thread does the
  single-threaded GPU memcpy and drops off the critical path.
- (c) **Preload order.** `cachectl preload_plan` adds a `cpu_repacked` class, using the exact predicate of
  `ggml_repack_get_optimal_repack_type` for the host ISA, and puts it **first**, ahead of the GPU classes, because
  the loader reads it first (E2). This closes the E4 gap between r2 items 2 and 4.

**Expected gain** (E3, E4; bit-identical by construction, checksums equal in the bench):
- Flash-Next **warm load −2.3 s** with (a) alone: 3.1 → 0.8 s repack, on a 4.8-5.7 s floor. With (b), up to
  **−3 s** (the repack hides behind the ~2-2.5 s of GPU upload).
- Flash-Next **cold load: removes the ~5-6 s single-thread fault-in** that r2 items 2 + 4 would otherwise leave.
  r2 item 4's "18.5 → 6-7 s" target is not reachable without this. Even without (c), 8 threads fault 8 regions in
  parallel, close to the disk rate.
- Every C1 Flash-Next arm loads 2-3 s faster, which also shortens queue time.
- It changes r2 item 15's gate: the Flash-Next floor is mostly repack, so the `AE_LOAD_TIMING` line (r2 item 4)
  must report **seconds per buffer context** (`CPU_REPACK` / `SYCL0` / `SYCL1` / draft). Without that, item 15 is
  judged on the wrong share.

**Effort.** S: ~40 lines of C++ in the loader (a, b), ~30 lines of Rust plus tests (c).
**C++ scope:** this is loader wiring, not a kernel, but it adds threading, so it needs the lead's OK.

**Risk.** Low:
- Reads and writes are disjoint and the repack functions are pure.
- 8 threads for under a second compete with Kev/Laya/embeddings; use `nice` and cap at 8.
- With (b), a load failure in a SYCL context must still join the tasks before the error returns (RAII guard).

**Files.**
- `engine/llama/src/llama-model-loader.cpp`:
  - `load_all_data` (:1673; the `ggml_backend_tensor_set` branch at :1860): task pool and join;
  - :1862-1865: hygiene drop per task;
  - one log line `repack: 13 tensors, 5.71 GiB, X s, N threads`.
- `engine/llama/src/llama-model.cpp`: ctx loop :2246, join after the last ctx under (b).
- `rust/cachectl/src/lib.rs`: `classify` gets `CpuRepacked`, plus the `preload_plan` order. Coordinate with
  r2-preload (owns `preload_plan`) and r2-hygiene (owns the class): one class, defined once.
- `tools/g0_report.py`: report the class separately.

**Tests that prove it.**
- Bit identity, no GPU: new `tests/test-repack-parallel.cpp` (CPU backend only). Build a `CPU_REPACK` buffer with
  synthetic 3D IQ4_NL, Q4_0 and Q4_K tensors ([640, 2560, 16] plus one odd shape), load through the serial path and
  through the loader's task helper, and `memcmp` the buffers. Also `AE_LOAD_CHECKSUM=1`: an xxh64 per `CPU_REPACK`
  tensor in the log, which must be equal between arms.
- Rust: `preload_plan` on the real Flash-Next header covers exactly the 13 tensors / 5.71 GiB as `cpu_repacked`,
  first, and no other `*_exps` below layer 42.
- GPU check (one job):
  1. Flash-Next warm ABAB, no drop between arms, threads unset vs 8 vs 8 + overlap. Gate: `loading → threadpool
     init` −1.5 s or more in both pairs; checksums equal; quality inside the A/A floor; smoke ≥ 8.
  2. Then one cold pair (drop the file, r2 preload with vs without `cpu_repacked`). Gate: cold load ≤ 0.6x.

## 2. Fault in model pages 2 MiB at a time: `MADV_HUGEPAGE` on the mapping, `MADV_POPULATE_READ` instead of `MAP_POPULATE`

**What.** Under `AE_MMAP_HUGEPAGE=1` in `llama_mmap::impl` (llama-mmap.cpp:712-765):
- drop `MAP_POPULATE` from the `mmap` flags;
- after `mmap`, `madvise(MADV_HUGEPAGE)` over `ranges_complement(lazy_ranges)`. The PLE table stays 4 KiB and
  `RANDOM`: it is a 26.8 GiB random-row lookup, where 2 MiB reads would amplify I/O;
- where today's code would populate (prefetch set, no lazy ranges: the 27B), call `madvise(MADV_POPULATE_READ)`.

On a `VM_HUGEPAGE` mapping the kernel's fault-around readahead uses PMD-order folios regardless of
`read_ahead_kb = 128`. E5 shows ext4 here produces them. Optionally, `cachectl prewarm --thp` does the same
mmap + `MADV_HUGEPAGE` + `MADV_POPULATE_READ` from the host, so prewarmed experts also sit in 2 MiB folios. The pread
path stays the default.

**Expected gain** (E5; output bit-identical):
- Every place where the engine faults file pages itself gets 2-3x faster single-thread reads:
  - the 27B populate: 17.7 GB, 16.8 s cold. Estimate **~10-11.5 s cold with no preload and no launcher change**;
    also ~4.5 M PTEs → ~9 K PMDs, the page-table component (i) of r2 item 3;
  - Flash-Next's GPU-tensor memcpy faults under hygiene;
  - item 1's repack reads when not preloaded;
  - decode-time refaults of evicted CPU experts on the router path. The claim sheet has Flash-Next 13.5 t/s cold
    against 18.5 warm, and 045a measured −26 % after a 27B run.
- This is the cheap fallback for every launch path that has no preload or prewarm (production until r2 item 13
  lands). Where r2 preload already runs, it adds little: keep whichever is faster on the 27B, as with r1 2(e).
- **No decode gain claimed** (E6).

**Effort.** XS: ~15 lines of C++ behind the switch. S for the optional `cachectl --thp` mode.

**Risk.** Low-medium:
- `THP defrag=madvise` means direct compaction when a 2 MiB folio is allocated. Under fragmented memory this can
  stall the load. The kernel falls back to small folios, so the result is correct but slower; measure it under the
  real memory state.
- Eviction works in 2 MiB units: a partly needed folio keeps neighbours resident.
- r2-hygiene's per-tensor `dontneed_fragment` may leave folios that straddle two tensors. Check gpu-class residency
  after load ≤ 1 %.
- No host or sysfs change: `madvise` acts on our own mapping only.

**Files.**
- `engine/llama/src/llama-mmap.cpp`: `impl(...)` :722-765 (flags, advise ranges, populate).
- `rust/cachectl/src/sys.rs` + `bin/cachectl.rs`: `prewarm --thp`, and `thp-probe` (a Rust port of
  `opus-4-scratch/thp_probe.cpp`: `mincore` picks non-resident ranges, so nothing of a running job is dropped).
- `rust/ae-plan/src/planner.rs`: env per model once measured.

**Tests that prove it.**
- Step 0, host-only, as an evalq I/O-only job like r1-coldstart's 0540: `cachectl thp-probe` on the **models**
  NVMe. Gate: `FilePmdMapped` ≥ 80 % of the range and single-thread fault-in ≥ 2x the 4 KiB rate. Stop here if not.
- Unit: `smaps` `FilePmdMapped` of the server process after load > 0 with the switch, 0 without.
- GPU check:
  - 27B: drop the file, ABAB switch 0 vs 1, no preload. Gate: `loading → threadpool init` ≤ 0.7x in both pairs;
    greedy 3 x 512 byte-identical.
  - Flash-Next "router-like cold" (drop, no prewarm), 0 vs 1: majflt and @4K of requests 1-3. Gate: first-3 @4K
    ≥ +15 % in both pairs.
  - Prewarmed C1 control: @4K within noise, so the warm path doesn't regress.

## 3. Load the Flash-Next draft GGUF while the main model loads, and drop the throwaway fit

**What.** Three serial startup terms on Flash-Next, in one small patch:
- (a) **Concurrent draft load.** `common_speculative_init_from_params` (common/speculative.cpp:2860-2878) does
  `common_model_load(draft)` and then `llama_init_from_model(model_dft, cparams)`. Only the context needs `ctx_tgt`
  (`n_ctx`, `ctx_other`). Split the function in two:
  - `common_speculative_load_draft_model(params_dft)`, started with `std::async` in server `load_model`
    (tools/server/server-context.cpp ~:1300-1362) right after `common_fit_apply` and before the target loads;
  - the existing init, which takes the finished model and creates only the MTP context.

  Switch `AE_DRAFT_PARALLEL_LOAD`, default off.
- (b) **`-fit off` from the planner** for plans that pin `-ngl` and `-ts` / `-ot` / `--n-cpu-moe`. The fit throws
  or says "no changes needed" for exactly these configs (E8). The two throwaway context reservations at
  `-c 65536` / `135168` disappear with it.
- (c) **Override regexes compiled once** per loader (E7). Same semantics; it rides with (a).

**Expected gain** (E7-E9; output identical: same bytes, and the fit changes nothing for these plans):
- Flash-Next warm start **−1 to −1.5 s**: draft 0.6-0.9 s hidden behind the main load, fit ≤ 0.5 s, regex 0.08 s.
- Per C1 arm and on cold starts **−2 to −3.5 s**: the draft load was 1.9-3.8 s serial; the context creation part
  stays serial.
- 27B: (b) and (c) only, ~0.1 s.

**Effort.** S-M. (a) ~60 lines of C++ in common/server, C++ scope. (b) is one planner default plus parity. (c) is
10 lines.

**Risk.** Medium for (a), low for (b) and (c):
- Two threads uploading to SYCL1 at once: check that device selection is per thread (the same question r2 item 3
  step 1 raises) or pass the queue explicitly.
- The draft's tensor overrides (none today) and `draft_device` must be fixed before the async start.

**Files.**
- (a) `common/speculative.cpp` :2830-2880, `common/speculative.h`, `tools/server/server-context.cpp` ~:1300-1362.
- (b) `rust/ae-plan/src/planner.rs` `base_config`, `ae/planner.py`, `tests/test_rust_plan.py`.
- (c) `src/llama-model-loader.cpp` :1350-1356 (a `std::vector<std::regex>` built once per loader).

**Tests that prove it.**
- (b) Planner golden test: `-fit off` is emitted exactly when `-ngl` plus a placement flag are present. Parity suite.
- (a) `AE_LOAD_CHECKSUM` over the draft's GPU tensors is equal between arms.
- GPU check: Flash-Next warm ABAB, switches off vs on. Gate: `loading → initializing` −0.8 s or more in both pairs;
  draft acceptance within ±0.02; quality inside the A/A floor; smoke ≥ 8.

## 4. One cold-start order for every launch: load-blocking bytes first, in loader order (planner)

**What.** A short plan rule that makes items 1-3 and r2 items 2 / 4 / 13 add up instead of fighting over the disk.
`ae-plan` emits `start.read_order` from the GGUF, the plan's `--n-cpu-moe` and the host ISA:
1. `cpu_repacked`;
2. GPU classes in **loader order**: per buffer context `SYCL0` then `SYCL1`, tensor-table order inside each, not
   file order (E2);
3. the draft GGUF;
4. `cpu_experts` (needed only at the first request);
5. never the PLE table.

cachectl preload and prewarm consume that list. The load-blocking bytes (Flash-Next: 5.71 + ~10.1 + 2.78 ≈ 18.6 GB,
about 4.5 s at the measured 4.0-4.3 GB/s pool rate) then finish before the loader needs them. The 34.6 GB of
experts streams in after them while the server warms up.

**Expected gain** (reasoning from the measured rates):
- Flash-Next cold switch to first token: about max(4.5 s disk, ~2-3 s warm floor after items 1 and 3) + first
  request.
- Today's order: r1 prewarm and the container start together, and the r2 preload is in file order. The loader then
  competes for the disk with 34.6 GB of expert reads in its first seconds. File order also puts the `SYCL1` layers'
  bytes ahead of others the loader needs earlier.
- No speed change once warm.

**Effort.** S. Rust only: `rust/ae-plan/src/planner.rs` (`start.read_order`), `rust/cachectl/src/lib.rs` (consume
the list), `ae/c1.py` and `tools/live_run.py` (one reader pool, in that order).

**Risk.** Low. The planner must mirror the loader's context order: add a test that fails if the loader's comparator
or buft names change.

**Tests that prove it.**
- Rust: on the real Flash-Next header the plan lists 13 `cpu_repacked`, then every `SYCL0` tensor before any `SYCL1`
  tensor (by `-ts 26,22` layer assignment), then the draft, then `cpu_experts`. Byte totals equal the class sums.
  The 27B gets the whole data section in loader order.
- GPU check: rides on item 1's cold pair. Gate: `loading → threadpool init` from a dropped cache ≤ 1.3x the warm
  load. Also record t(first token at ≥ 17.5 t/s).

---

## Corrections and notes for running items (no new work)

- **r2 items 2 + 4 (hygiene, preload):** see E4. If prewarm skips `cpu_repacked` (item 2) and preload skips all CPU
  experts (r2-preload 62ddd1e), the cold Flash-Next load regresses by ~5-6 s against today, where the CPU-expert
  prewarm reads those bytes by accident. Merge item 1(c) here together with r2 item 2, or keep `cpu_repacked` in the
  prewarm until it is in.
- **r2 item 3 step 0 / item 15:** the timing line needs per-context seconds (E3). On Flash-Next the "upload loop"
  share is below 50 % because the repack dominates, so item 15's gate would wrongly fail there.
- **r2 item 2's "free the ~5.7 GiB of file pages behind the repacked experts":** confirmed by E1. The tensors read
  the mapping once and never again.
- **Harness, queue time:** a C1 Flash-Next arm takes ~4.5 min (0522: healthy 21-36 s, warm-up ~60 s, speed ~2.5 min,
  G2 ~70 s, smoke ~14 s). The full-file drop makes each arm's GPU bytes cold, +10-24 s of load per arm, with no
  effect on what C1 controls (CPU-expert residency). Dropping only `cpu_experts` (or preloading the GPU classes per
  item 4) saves ~1 min per ABAB job. That is small, but the queue is the bottleneck.
- **Not proposed, measured as not worth it:** THP for decode (E6); THP on the anonymous repack buffer (E6); the regex
  loop on its own (E7, 0.08 s, only riding with item 3).

## Suggested order and seats

1. **Item 1 (a, c), then (b):** largest measured gain, closes the r2 gap. Opus medium; best done by the r2-preload
   or r2-hygiene worker, since they own the class and `preload_plan`. Needs the lead's C++-scope OK for the loader
   threading.
2. **Item 2 step 0:** a host-only I/O job, no model load. If it passes, the 15-line switch and the 27B / router-cold
   GPU checks. Opus medium (Sonnet medium could do the probe).
3. **Item 4:** Rust only, after item 1(c) and r2 item 4 merge.
4. **Item 3:** (b) is a planner default that can ship with any planner merge; (a) is Opus medium, C++ scope.

Combined target (estimates, not additive claims): Flash-Next warm load ~5 → ~2-2.5 s and cold load ~15-18 → ~5 s.
27B cold load 16.8 → ~10-11 s with item 2 alone (~7 s with r2 preload). All of it is bit-identical except where
noted (draft acceptance is checked only as a guard).
