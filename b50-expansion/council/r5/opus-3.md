# Council r5, member 3 (Opus): MoE / Flash-Next (CPU experts, RAM cache, expert placement, prefetch, determinism)

Read-only round. I ran nothing on the GPUs, started no containers and queued no jobs. Host reads only: cgroup files under
`/sys/fs/cgroup`, `mount`, `free`, `swapon --show`, `systemctl --user show evalq.service`.

Sources:
- autoengine master 7b6fd873 (`engine/llama`, `rust/`, `tools/`);
- council r1-r4 papers and VERIFIED-PLANs, ITERATIONS.md to 20:05Z, BACKLOG-ENGINE.md, the LIVE-TEST-RUNBOOK claim sheet;
- b50-lead STATUS (last 60 lines), worker STATUS files (b50-prefetch, r1-flagsweep-fn, r3-mmidq2, r3-repack);
- SIZING-FLASHNEXT.md, INTEGRATION-PLAN.md S0-S5, R2-AUDITS.md, the 0504 VTune summary
  (`evals/logs/0042-0504-b50-opus-s0-step-profile.log`), `state/ssd/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-061599/experts.tsv`.

Labels: [M] measured in an existing log, [C] code read, [D] arithmetic from [M]/[C], [E] my estimate.

Not repeated here (planned, staffed, measured or rejected): everything in r1-r4, in particular r4 items 2 (oneDNN off on
bf16nc), 6 (multi-row CPU dot + step 0 bench), 8 (residency keeper), 9 (idle-window L2/L3 prefetch); r2 item 8 (shared
expert hoist), r2 item 9 (MoE reduce; async host copies held); r1 item 8 (dynamic CPU split), r1 item 10 (pinned upload),
r3 item 3 (Q2_0 grouped GEMM), r3 item 4 (layout cells), r3 item 7 (small-batch MMID), r3 item 8 (pin re-test), r3 item 13
(file THP, never on CPU experts); S0.4 lock / G0, S1.1-S1.8, S5.1; SSD prefetch and id predictors (< 1 %).

| # | Idea | Phase | Expected gain | Effort | Output |
|---|---|---|---|---|---|
| 1 | Split timeline at the scheduler's existing sync points (S1.3, never staffed): wait / copy / CPU / launch per CPU layer | FN decode + prefill | 0 direct; decides 6 held gates with no extra GPU minutes | S | log only, bit-identical |
| 2 | Put the 13 smallest expert layers that already sit on GPU0 fully on GPU0 (`-ot`, no `-ts` change) | FN decode, prefill | prefill +15-25 % [D from ncm34]; decode 0 to +10 % [E], **only after r3 item 3** | S (flags + Rust class map) | A/A floor (GPU vs CPU arithmetic) |
| 3 | Kernel soft lock for the hot expert pages: one explicit page owner (a user unit) with `MemoryLow`, instead of mlock | FN live, C1 stability | 0 on a quiet C1 run; keeps live decode at warm 18.5 (vs 13-15 evicted) and cuts CACHE-UNSTABLE voids | XS-S + **owner** (root property) | none |
| 4 | Row-invariant verify: 3-row verify gives the same per-row bits as 1-row decode, so draft changes are identity-gated | all FN/27B draft work | 0 speed (aim: within -1 %); turns MTP/draft tuning into 15-min identity jobs | S probe, M fixes | bit-identical head on vs off |
| 5 | One D2H wait per CPU hand-off instead of one blocking copy per input | FN decode | +1-3 % @4K, +2-4 % head off [E]; gated by idea 1 | S | bit-identical |

Order I suggest: 1 first (it rides on any Flash-Next job once its image exists, and gates 2 and 5); 3 needs only an
owner answer and a host-only test; 4's probe is model-free on the CPU part; 2 after r3-mmidq2's verdict (job 0721).

---

## 1. Split timeline at the existing sync points (S1.3, minimal form)

**Evidence**
- [C] Plan S1.3 ("per-layer time profile: GPU dense, hand-off, CPU experts, at 1 and 3 rows; decides S1.4-S1.7") has no
  ITERATIONS row and no worker. Meanwhile at least six items are gated on numbers only it can give:
  - r2 item 9 part A: held until "wall minus GPU kernel time minus CPU-split time >= 3 ms per token";
  - r2 item 8 (hoist): "shared-expert chain >= 1.5 ms per token";
  - r4 item 9 (idle prefetch): "median GPU window >= 0.4 ms";
  - S1.6 (overlap GPU hot pass with CPU cold pass): "only if S1.3 shows they are comparable";
  - S1.4 (placement solver): needs the price of one CPU hand-off to compare a pin against a whole layer (idea 2);
  - r4 item 6: the CPU-expert share of the pass (its estimate assumed 35-45 %).
- [M] The only per-op profile mode (`GGML_SYCL_OP_PROFILE=1`) syncs per op. r2-mtpmerge showed that such a profile
  overstated a saving by ~10x (1.9-3.0 ms estimated, <= 0.3 ms real, ITERATIONS 17:02Z). The timeline below adds **no**
  syncs: the scheduler already blocks at every CPU-split boundary.
- [M] 0504 VTune (Flash-Next, head off): 7,405 `zeEventHostSynchronize` and 128,530 launches over ~33 tokens, i.e. ~224
  host syncs per token, ~5.3 per CPU-expert layer (42 layers) [D]. That count matches the copy path below [C].
- [C] `ggml_backend_sched_copy_input` (ggml-backend.cpp:2131) for a GPU->CPU input: the CPU backend has no
  `cpy_tensor_async`, so it runs `ggml_backend_synchronize(input_backend)` then `ggml_backend_tensor_copy`, which ends in
  `ggml_backend_sycl_buffer_get_tensor` = `memcpy(...).wait()` (ggml-sycl.cpp:1015). CPU->GPU inputs go through the
  staging `set_tensor` (ggml-sycl.cpp:918), which does not wait. `ggml_backend_graph_compute_async` on the CPU backend is
  synchronous, on SYCL it returns after the launches.

**Change** (switch `GGML_SCHED_TIMELINE=N`, default 0; log only)
- `ggml/src/ggml-backend.cpp`:
  - `ggml_backend_sched_compute_splits` (:2239): per split, `ggml_time_us()` before the input loop, after it, and after
    `ggml_backend_graph_compute_async`.
  - `ggml_backend_sched_copy_input` (:2131): time spent inside `ggml_backend_synchronize(input_backend)` (= waiting for
    the GPU segment) vs inside `ggml_backend_tensor_copy` (= the copy itself), plus the prefetch-event wait branch.
  - Accumulate per graph by category and by rows (`n_tokens` of the first node: 1, 2, 3, other), print one line every N
    graphs: `sched-timeline rows=3 graphs=64 splits=85 launch=… gpu_wait=… d2h=… cpu=… h2d=… other=… wall=…` (ms per
    graph), plus per-layer medians of `gpu_wait` (the GPU window r4 item 9 needs) and `d2h` (idea 5's gate).
- No new syncs, no output change. About 10 clock reads per split, < 10 us per pass.
- `tools/` (Python): a parser that turns the lines into a JSON record; `ae` attaches it to the run record when present.

**Expected** No speed change. It turns six held or gated items into decisions, using jobs that are already queued
(any Flash-Next job on an image with the patch: e.g. 0904 bf16nc or 0721 mmidq2 if their owners rebuild, else the next
master image).

**Effort** S (~120 lines C++ log-only, same class as `GGML_SYCL_MMID_STATS`, plus the parser). **Risk** none to output;
the only risk is a wrong attribution, covered by the wall check in the test.

**Test**
1. Unit: `tests/test-sched-timeline.cpp` on a CPU-only graph with a forced split: categories sum to the measured wall
   within 2 %; output tensors bitwise equal at switch 0 vs 1.
2. On the first Flash-Next job that carries it, both rows=1 and rows=3 lines: sum of categories within 3 % of the
   per-token wall from `/metrics`; decode within +-1 % of the same run's switch-0 arm (it must cost nothing).
3. Report: the six gate numbers above, in one table, to the lead.

## 2. The 13 smallest GPU0-side expert layers fully on GPU0 (flags + class map; after r3 item 3)

**Evidence**
- [M] GPU0 holds 5.3 GiB at 128K of ~16 (fit128k, ITERATIONS 03:50Z); r3 item 4 states "GPU0 has about 10 GiB idle".
  With `-ts 26,22`, layers 0-25 already run their dense part on GPU0 [C/M].
- [D, experts.tsv] Expert bytes per layer differ by up to 1.8x (1.31 MB to 2.33 MB per expert), but every layer routes 10
  of 512. So VRAM spent on whole expert layers saves CPU bytes at the **same rate per GiB whichever layer is chosen**;
  what differs is how many CPU hand-offs disappear. Smallest-first maximises that.
  - Layers 0-25, smallest first, within 8.4 GiB: **S = {1, 3, 5, 6, 7, 9, 10, 11, 13, 14, 16, 19, 25}**, 13 layers,
    8.39 GiB, **24.6 % of the CPU-expert bytes per row, 13 of 42 CPU splits removed**.
  - For comparison the ncm34 cell (layers 34-41, needed `-ts 41,8` and moved dense layers between cards): 7.45 GiB,
    21.8 % of the bytes, 8 splits.
- [M] ncm34 (0522): **prefill +15 % in both pairs**; short decode equal; @4K pairs disagreed (+22.8 / -8.2), every run
  CACHE-UNSTABLE (150-260K major faults).
- [C] Why decode may not move yet: at 3 verify rows a GPU-resident expert layer runs `ggml_sycl_mul_mat_id`
  (ggml-sycl.cpp:5929). The fused MMVQ path is taken only for `ne12 == 1`. At 3 rows it takes the device-scheduled
  grouped GEMM if the type is supported, **else it copies the ids to the host and waits (`stream->wait()`, :5998) and loops
  per expert**.
  - All 13 layers in S have the 460,800-byte down tensor, which is Q2_0 (30 of 48 downs; r3-mmidq2's count). Q2_0 is the
    one type missing from the grouped GEMM until r3 item 3 lands (job 0721).
  - So before r3 item 3, moving S to GPU trades a CPU hand-off for a host-synced per-expert loop. That is a plausible
    reason why ncm34 showed no short-decode gain, and it also hits layer 45 (Q2_0 down) of today's GPU-expert layers.

**Change** (flags and Rust only; no engine code)
- Launch cell: keep `-ts 26,22`; replace `--n-cpu-moe 42` with
  `-ot "blk\.(0|2|4|8|12|15|17|18|20|21|22|23|24|26|27|…|41)\.ffn_(gate|up|down)_exps=CPU"` (layers 0-41 minus S), so S's
  experts follow their layer to SYCL0. Run it on the r3-mmidq2 image with `GGML_SYCL_MMID_Q2_0=1` (or on master after
  item 3 merges).
- `rust/cachectl/src/lib.rs` `classify` (:55) / `class_ranges` (:74): today the CPU/GPU expert class is `layer < n_cpu_moe`.
  Add an explicit CPU-layer set (`--cpu-expert-layers 0,2,4,…`) so prewarm, residency, C1 drop and hygiene see S as
  `gpu_experts`. Without it, C1 prewarms 8.4 GiB that the GPU never reads from the page cache.
- `tools/live_run.py` `prewarm_for` (:254) and `rust/ae-plan/src/planner.rs` (+ `ae/planner.py` parity): emit the set
  from one plan knob (`expert_gpu_layers`), and count S in GPU0's VRAM fit.

**Expected**
- Prefill: the op-offload upload per ubatch shrinks by 24.6 %. ncm34 gave +15 % for 21.8 %, so **+15-25 %** [D].
- Decode, after r3 item 3: 24.6 % fewer CPU-expert bytes and 13 fewer hand-offs. If the CPU split + hand-off is ~40 % of
  the pass [E; idea 1 measures it], that is about **+8-12 %**. Before r3 item 3: about 0 (the ncm34 result). Honest
  range 0 to +10 % until idea 1's numbers exist.
- VRAM: GPU0 ~13.7 GiB at 128K (5.3 + 8.4), ~2 GiB headroom; GPU1 unchanged (no `-ts` change, draft head stays).

**Effort** S (one flags cell + ~60 lines of Rust + tests). **Risk** low to medium.
- Not bit-identical: GPU MMVQ vs CPU `vec_dot` sum in different orders, so it is judged on the A/A floor.
- VRAM at 128K on GPU0 must be checked (compute buffer growth in prefill).
- Overlap with r3 item 8 (hot pin) for the same GPU0 VRAM: a pin is ~2x more route-efficient per GiB (8 GiB covers 64 %
  of routes, SIZING table) but removes no hand-off. The S1.4 solver needs idea 1's hand-off price to choose. Run this cell
  first: it is flags only, and its timeline gives that price.

**Test**
1. cachectl: golden test that `--cpu-expert-layers` puts exactly S (8.39 GiB) in `gpu_experts`; planner golden + parity.
2. One Flash-Next job, C1 ABAB, frozen vs cell, both on the mmidq2 image with `GGML_SYCL_MMID_Q2_0=1`, timeline on: pp
   @4K and @16K, decode short and @4K, G2 + smoke, GPU0 VRAM peak at `-c 65536`; then `tools/fit128k.py` for the cell.
3. Ship: decode @4K >= +4 % in both pairs **or** prefill >= +8 % in both pairs with decode within +-2 %; GPU0 headroom
   >= 1.5 GiB at 128K; G2 inside the A/A floor; smoke >= 8.

## 3. Kernel soft lock for the hot expert pages: an explicit page owner with `MemoryLow`

**Evidence**
- [M] Page-cache state swings Flash-Next decode by up to 35 % (045a/c/e). 0566: residency 0.734 after a 27B run while
  "cached memory fell 9.7 GB from an outside cause". Whole jobs were void for CACHE-UNSTABLE (0526 all four runs, 0522).
- [M] S0.4 (mlock in rank order) failed G0, and it is bounded by the 18 GB rule: locked pages leave MemAvailable.
- [M, host read] cgroup v2 is mounted with **`memory_recursiveprot`**. `memory.low` is 0 on `system.slice`,
  `user.slice` and `noevia.slice`. Swap exists (8 G + 64 G file, 9.5 G used).
- [M, host read] The C1 prewarm runs on the host inside `evalq.service`
  (`/user.slice/user-1000.slice/user@1000.service/app.slice/evalq.service`, no limits, `memory.low` 0). A page is charged
  to the memcg that first faults it, so the experts are charged to whoever prewarmed them: evalq in C1, the live_run
  session scope in live runs, and the Flash-Next container (50g) for pages it re-faults itself.
- [C] `memory.low` is best-effort protection: under pressure the kernel reclaims unprotected memory first and takes
  protected memory only when nothing else is reclaimable. So it cannot OOM anyone the way mlock or `memory.min` can, and
  page cache under it still counts in MemAvailable (the 18 GB watchdog stays honest).

**Change**
- (a) No host change: one explicit page owner. `tools/live_run.py` and the evalq C1 pre-command start the prewarm, and r4
  item 8's keeper if it ships, as a transient user unit:
  `systemd-run --user --unit ae-expert-hold --slice app.slice -p MemoryMax=36G cachectl keep …` (or `prewarm`).
  The expert pages are then charged to one known cgroup.
  - Its `memory.stat` gives exact resident file bytes without mincore walks.
  - The Flash-Next container's own 50g limit no longer covers these pages, so its anonymous growth (checkpoints, r4
    item 4) cannot evict them through memcg-limited reclaim.
  - **Correction to r4 item 8:** run the keeper in this unit, not inside the container. Inside the container its pages
    count against the 50g, which is the pressure we want to avoid. Not in dev.slice (11 GiB max), which was r4's
    concern.
- (b) **Owner decision, root, runtime only:** `systemctl set-property --runtime user-1000.slice MemoryLow=20G` and the
  same on `user@1000.service`; then `systemctl --user set-property --runtime app.slice MemoryLow=20G` and `-p
  MemoryLow=20G` on the unit. 20 GiB = 94 % of routes (SIZING table); never all 34 GiB, never the PLE table.
  `--runtime` is gone at reboot; `live_run` resets it in its `finally`.

**Expected**
- Quiet C1 runs: 0. Live sessions and model switches: the hot set stays resident through outside pressure (Nextcloud sync,
  docker pulls, the 27B's file reads), so decode stays at the warm ~18.5 t/s @4K instead of 13-15 until pages fault
  back, and the switch back to Flash-Next after a 27B run needs no re-read of ~9 GB.
- Fewer void CACHE-UNSTABLE jobs. That is GPU-queue time.

**Effort** (a) S (launch wiring + tests), (b) XS but needs Sebastian. **Risk**
- Under real memory pressure the kernel now reclaims production first (noevia.slice: Kev, Laya, embeddings; 8 GB now),
  including swapping their anon. Keep the protection at 20 GiB, and gate on the Kev/Laya probe below.
- If (b) is refused, (a) alone still removes the in-container eviction and gives exact accounting.

**Test**
1. Unit (Python/Rust): the unit command line, the reset in `finally`, `MemoryLow` never above 20 GiB or above
   MemAvailable - 22 GB.
2. Host-only, no GPU (QA-named files only): prewarm the hot 16 GiB in `ae-expert-hold`, then read the 27B GGUF once from
   an evalq-side process (the 0566 pressure shape). Unit residency after: low 0 vs low 20G. Ship (b) if >= 0.98 vs the
   measured baseline (0566: 0.73), MemAvailable never below 18 GB, and Kev :11435 / Laya :18040 latency under a read-only
   one-request-per-second probe within +10 % of the low-0 arm.
3. GPU: the 0566 shape (27B run, then Flash-Next @4K) once with low on. Flash-Next @4K within 3 % of a C1-warm run.

## 4. Row-invariant verify: same bits for a row whether 1 or 3 rows run

**Evidence**
- [M] 27B: "today's path itself is not greedy-stable across draft shapes (off vs off+pmin diverge at token 4 and 326)"
  (r2-mtpmerge, ITERATIONS 17:02Z). So any draft change (n, p-min, trim, merged catch-up) cannot be identity-gated today
  and goes to two ABAB pairs plus a floor.
- [M] Flash-Next identity checks so far run head off (r2-fnalias: "identity (DNN=0, head off)"). r4 item 2 removes the
  launch-to-launch noise; nothing removes the row-count dependence.
- [C/M] Several paths are already row-invariant:
  - the ncols MMVQ template gave 8/8 bitwise-identical text vs the per-column loop (IQ4NL arms, ITERATIONS 16:02Z);
  - bf16nc's `GGML_SYCL_BF16_NCOLS=2` sends n = 1 through the same kernel as n = 2..8 (ITERATIONS 07:40Z);
  - CPU `MUL_MAT_ID` computes each row with its own `vec_dot` below 8 rows (`_one_chunk`; r4 item 6 keeps that bitwise).
- [C] Suspects that change with the row count: the XMX multi-column path (`GGML_SYCL_XMX_MAX_COLS`), oneDNN for BF16 at
  > 1 column without bf16nc, flash attention split heuristics that depend on the number of query rows, and the GPU
  `MUL_MAT_ID` at 3 rows (grouped GEMM or per-expert loop vs the fused MMVQ at 1 row, ggml-sycl.cpp:5944-5975).

**Change**
- Step 0 (probe, no new kernel): `tools/rowdiff` (C++ next to `tests/`, eval callback like `llama-eval-callback`). It
  runs the same prefix as 1 row and as row 0 of a 3-row batch and reports the first op per layer whose output row
  differs bitwise. CPU backend first (model-free with a tiny random qwen4exp GGUF from `tests/`), then one Flash-Next
  and one 27B listing on the GPUs.
- Step 1: switch `GGML_ROW_INVARIANT=1` (default 0) that routes rows <= 8 only to kernels whose per-row arithmetic does
  not depend on the batch:
  - ncols MMVQ/DMMV for n = 1..8, including n = 1, as BF16_NCOLS=2 does;
  - XMX multi-column off below 9 rows;
  - an FA split count from kv length only;
  - GPU MMID at 2-8 rows through the fused MMVQ per row (r3 item 7's kernel, if it ships, must keep this property).
  - Files: `ggml/src/ggml-sycl/ggml-sycl.cpp` (mul_mat dispatch, `ggml_sycl_mul_mat_id`), `fattn.cpp` (split choice),
    `common.hpp` (switch). C++ scope, wiring only.
- Then an `ae-quick` gate "draft-invariant": greedy text with the head on equals the head-off reference.

**Expected** Speed within -1 % (the ncols kernels are already the fast path at 2-3 rows). The value is in the queue:
- every MTP/draft item (S1.5, S2.4, P2, U4, d-trim, r2-mtpmerge's fix) becomes one ~15-min identity job, instead of two
  C1 pairs against a floor;
- it proves that speculation is lossless for the claim sheet;
- D1 `-np 2` answers then match single-user answers.

**Effort** S for step 0, M for step 1 (depends on the probe's list). **Risk** low.
- If the XMX path is the main source and also the fast one, the switch costs speed. Then it stays a test-only setting
  (used for identity gating, not shipped), which still pays off.

**Test**
1. Step 0: CPU listing must show zero differing ops (expected from the code). Otherwise the probe is wrong.
2. test-backend-ops: for MUL_MAT / MUL_MAT_ID / FLASH_ATTN_EXT with switch 1, row 0 of an n-row case is bitwise equal
   to the 1-row case, n = 2..8, SYCL0 and SYCL1.
3. GPU (rides on item 2 of r4 once it ships): 24 G2 prompts x 512 tokens, head off vs head on (n = 2, and p-min 0.75):
   24/24 identical text at switch 1; @4K decode within -1 % of switch 0 in both rounds.

## 5. One D2H wait per CPU hand-off instead of one blocking copy per input (gated by idea 1)

**Evidence**
- [C] For every input of a CPU split that lives on a GPU, `ggml_backend_sched_copy_input` (:2131) does a full queue
  synchronize and then a blocking `memcpy(...).wait()` (`ggml_backend_sycl_buffer_get_tensor`, ggml-sycl.cpp:1015). An
  MoE CPU split has several such inputs (the normed hidden, the selected ids, the router weights). The host buffers are
  already pinned (llama-context.cpp:669 uses the device's host buffer type), so each copy is a short DMA plus a host wake.
- [M] ~5.3 host syncs per CPU-expert layer per token (0504, [D] above). 16 of the 42 CPU layers sit on GPU1, which has
  the slow link (PCIe 4.0 x4, r3 item 4).
- [C] The fork already does the async variant for one case: `ggml_backend_sched_prefetch_inputs` (:2186) uses
  `ggml_backend_tensor_get_async` + one event for inputs computed in earlier splits. The case left is inputs written in
  the immediately preceding GPU split, which is every MoE split.
- [C] This is not r2 item 9 part A. Part A made host copies asynchronous past the split boundary, the stale-data class
  that was held. Here the CPU split still waits for all its inputs before it starts; only the number of round trips
  changes.

**Change** (switch `GGML_SCHED_COALESCE_D2H=1`, default 0)
- `ggml_backend_sched_compute_splits` (:2239): when the split backend is the CPU, first pass over the inputs. For every
  input whose backend has `get_tensor_async` and whose copy is in a host buffer (the same conditions as
  `prefetch_inputs`), enqueue `ggml_backend_tensor_get_async` into `input_cpy->data`. Then call one
  `ggml_backend_synchronize` per distinct input backend. Then run today's loop for the rest (user inputs, host weights,
  anything not handled).
- The in-order queue keeps every copy after its producer kernel. The CPU split starts only after the single wait. Bytes
  are identical.

**Expected** [E] With ~3 device inputs per MoE split and ~15-25 us per blocking round trip, about 2 x 20 us x 42 =
~1.7 ms per pass: +1.5 % @4K head on, +3 % head off. Idea 1's `d2h` column decides. Build only if the median `d2h` per
CPU split is >= 50 us.

**Effort** S (~50 lines, C++ scope in the scheduler). **Risk** low: the same API the fork's prefetch path already uses.
The one hazard is a view input whose `input_cpy` aliases another input's buffer region; skip views in the first pass.

**Test**
1. `tests/test-sched-coalesce.cpp`: CPU + SYCL0 graph with a CPU split that reads three GPU tensors (one a view):
   outputs bitwise equal at switch 0 vs 1; the timeline shows one wait per split at switch 1.
2. Flash-Next identity (r4 item 2's gate, or the 37-47-token set) switch 0 vs 1, then one C1 pair @4K and short:
   >= +1.5 % @4K in both rounds or reject; timeline `d2h` per split at least halved.

---

## Notes for running items (no new work)

- **r3-mmidq2 (0721):** besides prefill, record decode @4K head on. Layer 45 of today's GPU-expert layers has a Q2_0 down,
  so at 3 verify rows it takes the host-wait per-expert loop (ggml-sycl.cpp:5998) on every pass. If it is measurable,
  that is a decode gain of item 3 too, and it is idea 2's precondition.
- **r3 item 8 (pin re-test) and S1.4:** compare the pin with idea 2 at equal GPU0 VRAM, using idea 1's hand-off price.
  Whole small layers remove hand-offs; a pin covers ~2x more routes per GiB. Neither result transfers to the other
  without that price.
- **r4 item 8 (keeper):** run it as the `ae-expert-hold` user unit of idea 3(a), not inside the Flash-Next container
  (pages charged there count against the 50g that checkpoints grow into).
- **r4 item 9 (idle prefetch):** its "window >= 0.4 ms" gate can be read from idea 1's per-layer `gpu_wait` median, no
  stats code of its own.

## Considered, not proposed

- **Fusing the CPU-side MoE tail** (`ffn_moe_weighted` mul + 9 `ggml_add` views, llama-graph.cpp:2808-2829, all on the CPU
  for CPU layers, one barrier each): ~11 barriers x 42 layers, about 0.5-1 ms per pass [E], < 1 %. Revisit only if idea 1
  shows the CPU split's non-MMID time >= 2 ms.
- **Mid-pass dropping of the third verify row when its experts grow the union:** lossless, but it only beats
  confidence-scheduled draft length (S1.5 / P2) when the router's union is known before the draft probability, which it
  is not at layer 0. Graph surgery for little.
- **Renumbering experts by hotness** (permute expert slices and router rows so the hot set is contiguous): bytes
  unchanged, helps only lock and prewarm range counts. Router-tie order changes make it not provably bit-identical.
- **AVX-VNNI for the IQ grid kernels:** the images are built `GGML_NATIVE=ON` on this host, so VNNI is compiled where
  it applies. The IQ2/IQ3 kernels apply a per-32 scale in `madd_epi16`, which `dpbusd` would turn into a slower 32-bit
  multiply. No gain.
