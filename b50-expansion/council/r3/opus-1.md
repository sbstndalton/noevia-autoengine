# Council r3, member 1 (Opus): decode kernels, GPU-to-GPU exchange, MTP draft path

Read-only pass, 2026-11-14 ~10:56-11:30Z. No GPU, no containers, no jobs, no edits outside council/r3. Sources: council/r2/VERIFIED-PLAN.md,
council/r1/VERIFIED-PLAN.md, all r1/r2 papers (headings + my own two), b50-lead STATUS (last 60 lines), ITERATIONS.md, BACKLOG-ENGINE.md,
LIVE-TEST-RUNBOOK claim sheet, INTEGRATION-PLAN §11, DRIVER-FIXES.md, the 27B per-op profile `agents/b50-link-runs/s3-iq4nl/prof+nl/prof-1.tsv`
(job 0511, 80 verify passes, -sm tensor, MTP n=2, legacy exchange), its server.log, the b50-link probe output `agents/b50-link-runs/s0/probe.txt`,
the Flash-Next VTune of job 0504, the 021b server.log, the UR adapter libraries in `/srv/noevia-models/b50-link/libs-b303/` (strings only), and
code on autoengine master 7715483 (`engine/llama`, `rust/b50-link`).

**Not repeated:** everything in r1 items 1-14 and r2 items 1-15 with their rejected/held lists (IQ4 reorder + IQ4_XS glu, DeltaNet GET_ROWS
fold, slot order as input, conv fusion, l2-in-GDN, same-input pairs, KV-once FA, sparse FA verify rows, prefill exchange pipeline, relay without
host memcpy, merged MTP catch-up, MTP head trim incl. tensor split, MTP window, device top-k under tensor split [held], shape/env sweeps incl. the
UR immediate-cmdlist/batch/discarded-event matrix, graph replay, devring/peer/IPC/device spins). Gains are single-item estimates from a
per-op-synced profile (tiny kernels discounted 30-50 %); they do not stack, and none may be quoted before its own ABAB.

Pass today: 27B ~86 ms per 3-row verify pass (25.1 t/s @4K claim); Flash-Next ~110 ms per pass (18.5 @4K warm).

---

## 1. Move the small exchange copies off the copy engine: env cell first, then compute-kernel copies (27B; Flash-Next hand-offs)

**Evidence.**
- The decode allreduce is still 130 calls/pass at 49.0 µs = 6.4 ms/pass per card (prof-1.tsv `ALLREDUCE|dev2|rows3|61440B`, 10,400 calls).
- b50-link's isolated probe (s0/probe.txt, `sep-legacy`, the 27B's separate-context exchange) gives a clean cost curve:
  20,480 B = 25.8 µs (host wait for D2H 11.7), 61,440 B = 43.9 µs (20.8), 245,760 B = 128.8 µs (72.0); an empty kernel pair is 2.9 µs.
  The incremental rate is ~2.2 GB/s for the whole round trip and ~3.6 GB/s for D2H alone, on links of PCIe Gen5 x8 (GPU0) and Gen4 x4 (GPU1,
  ~7 GB/s). Small copies run at half the slower link's rate or less, plus ~10 µs fixed per direction.
- ggml-sycl's queues are in-order (dpct/helper.hpp:753-763). Every exchange puts two copy commands per card between compute kernels
  (ggml-sycl.cpp:8174-8196 fast path, :8232-8241 legacy, b50link.cpp:416-433 for B50LINK=2). The Level Zero adapter in our libs has
  `UR_L0_USE_COPY_ENGINE`, `UR_L0_USE_COPY_ENGINE_FOR_IN_ORDER_QUEUE` (v1 adapter) and `UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD` (v2 adapter),
  checked with `strings` on libur_adapter_level_zero{,_v2}.so.0.12.0. So each small copy probably hops compute engine -> copy engine -> compute
  engine with a cross-engine semaphore each way. **Never measured:** r1 item 2(c)'s matrix has immediate cmdlists, batch size and discarded
  events, not the copy engine.
- Flash-Next has the same pattern on its CPU-expert hand-offs (42 layers x a D2H + H2D of ~10-30 KB per token; VTune 0504: 7,405
  zeEventHostSynchronize, 8,621 memcopies in a tg32 run).

**Change.**
- Step 0, no engine code (one short evalq job, no model): re-run the existing probe `rust/b50-link/probe/devring_probe.cpp` section
  `sep-legacy` with (a) defaults, (b) `UR_L0_USE_COPY_ENGINE=0`, (c) `UR_L0_USE_COPY_ENGINE_FOR_IN_ORDER_QUEUE=0`,
  (d) `UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1` (log the adapter with `SYCL_UR_TRACE=1`; only the cells for the adapter in use count). Add one probe
  section `sep-kcopy` (our code, probe only): D2H as a `parallel_for` that stores the device partial into the own-context pinned buffer, the host
  memcpy unchanged, and the add kernel reading the peer partial **directly from the own-context pinned buffer** (no H2D command). The probe already
  checks data. Same sizes, 512 calls.
- Step 1, if (b)/(c)/(d) win: an env cell in r1-flagsweep-27b (27B decode ABAB) and in r1-flagsweep-fn (Flash-Next C1 ABAB, decode and
  prefill), because the env also moves the bulk copies (27B prefill allreduce, Flash-Next expert uploads 9.8 GB per prefill in 0504).
- Step 2, if `sep-kcopy` wins or the env hurts prefill: C++ wiring behind `GGML_SYCL_XCHG_KCOPY=1` (default 0), only for nbytes < 1 MB:
  - `ggml_sycl_comm_exchange` (:8215) and `ggml_sycl_b50link_xchg_exchange` (b50link.cpp:382): the D2H becomes a store kernel into the slot;
    the H2D goes away; the slot's reuse guard (`x->h2d[d][s]`, b50link.cpp:432) becomes the event of the kernel that reads the slot.
  - `ggml_backend_sycl_comm_allreduce_tensor` small path (:8420-8447): the add reads `tmp` = the own-context pinned slot (sl.inp[d] /
    host_in[d]) instead of the device buffer. Bytes and the add order (`out += peer`) are unchanged, so the result is bit-identical.
  - Flash-Next (step 3, own switch `GGML_SYCL_SMALL_KCOPY`): `ggml_backend_sycl_get_tensor_async` / `set_tensor_async` use a kernel copy when
    nbytes < 64 KB and the host pointer is SYCL host USM of the queue's context (`sycl::get_pointer_type`), else today's memcpy.
  DRIVER-FIXES #2 (GPU->host stores invisible to the other card *while the kernel runs*) does not apply: the relay or host only reads after the
  store kernel's completion event, exactly as it waits on the D2H event today. No device spin anywhere (INTEGRATION-PLAN §11 respected).

**Expected gain.** If the 61 KB exchange drops from ~44-49 µs to ~25-30 µs (one direction at ~6 GB/s plus one relay copy): 130 x 15-20 µs =
**2.0-2.6 ms/pass, 27B +2.3-3.1 %**; Flash-Next 84 hand-offs x 5-10 µs = 0.4-0.8 ms per pass, +0.4-0.7 %. Zero if the probe shows the copy
engine is not the cost; then this item closes after one 10-minute probe job.
**Effort** step 0 S (probe section + 4 env runs), step 2 M. **Risk** low for step 0; step 2 is stale-data class (the reuse guard moves to a
different event), so it needs the existing `GGML_SYCL_B50LINK_STALL_AT`/`FAULT_AT` hooks and xchg_sim coverage.
**Test.**
1. Probe: per_call_us at 20/61/246 KB for each cell, data check on every call with a rotating pattern (stale data shows as a pattern mismatch).
   Go to step 2 only if one variant is <= 0.7x of defaults at 61 KB.
2. Engine: 27B greedy 3 x 512 byte-identical switch 0 vs 1 with MTP on, legacy and B50LINK=2; injected stall/fault fails the same pass as today.
3. 27B ABAB @4K >= +1.5 % in both pairs, prefill within +-1 %, smoke >= 9. Flash-Next C1 ABAB >= +1 % @4K or report as no gain.

## 2. One kernel for the exchange tail on the 27B: residual add with two uses, the allreduce add, and the gated norm (bit-identical)

**Evidence.** prof-1.tsv, dev1, per verify pass: `ADD rows3` 128 calls at 8.2 µs (1.06 ms), `RMS_NORM+fused1 rows3` 132 at 9.8 µs (1.29 ms),
while the fused `ADD+fused2 rows3` runs only 50 times. Cause in code: in qwen35.cpp:181/185/196 the residual ADD output feeds both the norm and
the next residual ADD (2 uses). `ggml_can_fuse_ext` (ggml-impl.h:744-770) needs exactly one use for every node but the last, so the
ADD -> RMS_NORM -> MUL matcher (ggml-sycl.cpp:6886-6891) never fires on the residual stream. The fused kernel already writes the raw ADD sum
to the ADD's own tensor for "any consumer other than the norm" (norm.cpp:1068-1097, the `dst2` output), so only the matcher blocks it. Both
paths run the same `rms_norm_f32` template with the device work-group size for 5120 columns (norm.cpp:576-627 vs the rms_norm_mul path).
Separately, every small-path allreduce launches its own `out += tmp` kernel per card (ggml-sycl.cpp:8434-8446, 130/pass), and the DeltaNet
gated norm is two kernels per layer (qwen35.cpp:252-260: `RMS_NORM+fused1 rows24` 57/pass at 12.7 µs and `UNARY+fused1 rows24` 57/pass at 11.7 µs).

**Change** (each step its own switch, default off; C++ wiring in the SYCL fusion matcher, the kernels exist or are one-template variants):
- (a) `GGML_SYCL_FUSE_RESID2`: in graph_compute, match ADD -> RMS_NORM -> MUL with `ggml_can_fuse_subgraph(cgraph, i, {ADD, RMS_NORM, MUL},
  {i, i + 2})` (ADD and MUL are outputs) and call the existing `ggml_sycl_op_add_rms_norm_mul_fused`. About 10 lines.
- (b) `GGML_SYCL_FUSE_AR_ADD`: the small-path allreduce does not launch its add; it records per device `{X = tensors[d]->data, tmp, nelem}`.
  In the next graph_compute on that device, if node 0 is the (a) chain and one ADD operand is X, run a three-input variant
  (x = local + peer, in today's order, then + residual, writes X, the residual and the normed output). Any other first node, a
  `synchronize`, `get_tensor(_async)` or graph end flushes the deferred add with today's kernel first. If item 1 step 2 is in, `tmp` is the
  pinned slot, so this kernel is also the H2D.
- (c) `GGML_SYCL_FUSE_GATED_NORM`: RMS_NORM -> MUL(w) plus UNARY(silu, z) -> MUL into one kernel per head row (128 columns, the
  WARP_SIZE path of the same template), using the same silu expression as `ggml_sycl_op_unary_mul_fused`.

**Expected gain** (real launch cost ~4-7 µs each after the per-op-sync discount): (a) 128 launches, 0.5-0.9 ms = **+0.6-1.0 %**;
(b) 130 launches, another **+0.6-1.0 %**; (c) 48 launches, **+0.3-0.5 %**. All three ≈ **+1.5-2.5 % 27B decode**. Flash-Next uses
hyper-connections, so check its graph for the same two-use pattern before claiming anything there.
**Effort** (a) S, (b) M, (c) S-M. **Risk** (a) low; (b) medium (deferred state must flush on every path, stale-data class); (c) low.
**Files.** `ggml/src/ggml-sycl/ggml-sycl.cpp` (graph_compute matcher near :6886; allreduce small path :8420-8447; flush in
`ggml_backend_sycl_synchronize` / `get_tensor_async`), `fusion.cpp` (`ggml_sycl_can_fuse` multi-output form), `norm.cpp` (three-input and
gated-norm variants of `add_rms_norm_mul_f32_sycl`), `tests/test-backend-ops.cpp` (ADD with a second consumer + RMS_NORM + MUL, 5120 x {1,3,4};
gated norm 128 x 24 x 3).
**Test.** test-backend-ops new cases OK on SYCL0/SYCL1; op profile shows `ADD rows3` and the rows24 pair gone at decode; 27B greedy 3 x 512
byte-identical switch 0 vs 1 for each step (MTP on, so partial accepts and the catch-up run); 27B ABAB @4K >= +1.5 % for (a)+(b)+(c) together in
both pairs, smoke >= 9. Fold into r2 item 6's branch if that worker prefers one 27B ABAB for the small-launch items.

## 3. Fill L2 with the next weights while the GPU waits (exchange bubble on the 27B, CPU-expert window on Flash-Next; bit-identical)

**Evidence.** The compute engine idles inside every 27B exchange: the probe's 61 KB call is 43.9 µs with 20.8 µs of it the D2H alone, and
nothing in the queue can start before the H2D + add. On Flash-Next the GPU waits through each CPU-expert split: ~14 ms of CPU experts per
token over 42 layers ≈ 330 µs per layer (INTEGRATION-PLAN Note B; VTune 0504: 7,405 host syncs). The first node after each window is a large
mat-vec: on the 27B the fused gate+up (2 x 23.7 MB iq4_xs or 2 x 30.6 MB q5_K per card) or the next layer's qkv (q5_K 5120x5120, 18 MB);
it starts cold from DRAM at ~200 GB/s. The tree already uses `sycl::ext::oneapi::experimental::prefetch` (fattn-dpas.cpp:375, L1 hint);
no mat-vec path uses it and no kernel sets cache hints (grep), so prefetched lines are usable by ordinary loads.

**Change** (switch `GGML_SYCL_PREFETCH_MB`, default 0 = off):
- Step 0, microbenchmark, no model (own small bench in `tests/` or the b50-link probe dir): flush L2 with a 64 MB read, then optionally a
  prefetch kernel over the first P MB of a weight (P = 2, 4, 8, 16; for reorder layouts the first R rows of the qs section **and** of the
  scale section), then the real mat-vec (q5_K 5120x5120 n=3, fused iq4_xs 5120x8704 n=3, BF16 320x10240 n=1). Report µs saved vs P and
  `sycl::info::device::global_mem_cache_size`.
- 27B: a per-device table learnt in graph_compute (first MUL_MAT src0 of the subgraph after allreduce k, pointer + bytes; reset when the graph
  shape changes). In `ggml_backend_sycl_comm_allreduce_tensor`, right after the D2H is enqueued and before the H2D, enqueue on each queue a
  prefetch of entry k+1, capped at P MB (P from step 0, sized so it ends before the relay normally delivers). Works for the legacy and the
  B50LINK=2 exchange.
- Flash-Next: in `ggml_backend_sched_compute_splits` (ggml-backend.cpp), after the inputs of a CPU split are copied and synchronized, and when
  the next split runs on a SYCL backend, call a new proc `ggml_backend_sycl_prefetch` (via `get_proc_address`, like the comm entry points) with
  that split's first GPU-resident MUL_MAT / MUL_MAT_ID src0 ranges, capped at P MB. The prefetch then runs while the CPU computes the experts.

**Expected gain.** 27B: a 4-6 MB prefetch fits the bubble; if the next mat-vec reads that part from L2, it saves ~15-25 µs per exchange at
most; at half of that, 130 x 8-12 µs = **1.0-1.6 ms/pass, +1.2-1.9 %**. Flash-Next: up to the L2 size per window; at 30-60 µs saved per
CPU layer, 42 x = **1.3-2.5 ms per pass, +1.2-2.3 %**. Both are bounds until step 0 shows the L2 hit rate on this card.
**Effort** M (bench S, one prefetch kernel, two small wiring points). **Risk** low for correctness (cache-only); performance risk if a
prefetch delays the H2D (hence the cap) or if research-2 #6 (r3) makes weight reads bypass L2 (then this item and that one must be measured
together).
**Files.** `ggml/src/ggml-sycl/ggml-sycl.cpp` (prefetch kernel, table, allreduce hook, new proc), `ggml/src/ggml-backend.cpp`
(`ggml_backend_sched_compute_splits` hook; coordinate with r2 item 8's `ggml_backend_sched_split_graph` change), bench file.
**Test.** Step 0 gate: >= 8 µs saved per call at P = 4 MB on the 27B shapes, else stop. Then 27B greedy 3 x 512 byte-identical (sanity),
Flash-Next identity prompt set (0517's 37-47-token prompts) byte-identical prefetch 0 vs P; 27B ABAB @4K >= +1 %; Flash-Next C1 ABAB @4K
>= +1 % in both pairs.

## 4. Flash-Next under tensor split: a flags-only probe first (never tried)

**Evidence.**
- Tensor split took the 27B from 13.0 t/s (layer split, 044d) to 25.1 @4K (048a). Flash-Next has only ever run layer split (-ts 26,22): each
  card idles while the other runs its half of the layers. GPU weights are lopsided (043a: GPU0 3.74 GiB, GPU1 11.95 GiB) and GPU1 has 1.0 GiB
  headroom at 128K (fit128k).
- The tree allows it: qwen4exp is not in the refusal list of `llm_arch_supports_sm_tensor` (llama-arch.cpp:1435-1475; the check is
  llama-model.cpp:404-405), and the split rules already carry qwen4exp cases: QSA indexer cache mirrored (llama-model.cpp:581-583), PLE conv
  state mirrored (:585-588), routed value experts split like attn_v (:594-596), the DeltaNet segments (:692-693). The `hc_*` BF16 projections
  fall to "everything else -> mirrored" (:679), so they would run on both cards in parallel (no exchange, no saving). Only deepseek2 is excluded
  by the planner (ITERATIONS 031b note).
- Unknown and the main risk: CPU-resident experts (`--n-cpu-moe 42`) under the meta device. `ffn_down_exps` splits AXIS_0 (partial sums,
  llama-model.cpp:656-657) on the GPU; how the meta backend treats an expert output computed whole on the CPU is not visible from the code I read.

**Change.** Step 0 is flags only (r1-flagsweep-fn or autoengine): one evalq job on the frozen image, Flash-Next with `-sm tensor` (no `-ts`),
`--n-cpu-moe 42`, MTP n=2, `-c 4096`, env as the 27B (`SYCL_ENABLE_DEFAULT_CONTEXTS=0`, `GGML_SYCL_DEV2DEV_MEMCPY=2`; the shared-context path
crashed in 017a). Record: load OK or the exact assert, buffer sizes per card, 8-prompt G2 against the frozen layer-split config, smoke, and
decode short/@4K. If it loads and G2 passes: C1 ABAB vs frozen; then an ncm sweep (34, 30), since the GPU experts now split over both cards.
Step 1 (C++ scope, only if step 0 is >= +5 %): split rules for the `hc_*` pairs so the ~16 ms/token of BF16 halves too, plus B50LINK=2 for the
exchange.
**Expected gain.** Honest range **-5 % to +12 % Flash-Next decode** at step 0: the non-mirrored GPU work (~15-25 ms/pass) halves, the hc work
does not, and it adds 96 allreduces (~4.3 ms at today's 45 µs) plus hand-offs from a mirrored state. VRAM balance is a sure side gain (both
cards ~8-9 GiB + 1.2 GiB mirrored hc), which matters for 128K and for the GPU-expert items. Effort S for step 0, M-L for step 1.
**Risk.** Step 0 only costs a GPU slot. Wrong output is possible if CPU experts and partial sums do not compose; G2 catches it.
**Interaction.** r3 opus-3 #3 (all CPU-expert layers on GPU0 by `-ts`) is the competing layout; run both against the same frozen control.
**Test.** G2 pass and smoke >= 8 before any speed number; C1 ABAB >= +5 % @4K in both pairs; fit128k completes with >= 0.4 GiB per card.

## 5. Corrections and notes for running items (no new work items)

- **The 27B `-bs` result (021b, "rejected by measurement" in INTEGRATION-PLAN) measured nothing.** `llama_context::set_sampler` refuses backend
  sampling under SPLIT_MODE_TENSOR (llama-context.cpp:2209-2219), and 021b's server.log says so: `set_sampler: backend sampling not supported
  with SPLIT_MODE_TENSOR; using CPU`. The MTP draft's own backend top-k chain falls back the same way (`backend offload failed for seq_id=0;
  using CPU sampler`, prof+nl/server.log and 021b). So device sampling has never run on the 27B. When r1 item 2(d) gives the per-pass host gap,
  re-open the held r1 opus-1 #5 step 1 (device top-k under tensor split) with this fact; do not cite 021b against it.
- **For r2 item 5 (r2-mtpmerge):** under tensor split the target h rows are NOT on the device. The meta device has no events
  (ggml-backend-meta.cpp:193-195, event_record/event_wait null at the backend iface), so `h_nextn_dev_alloc` fails ("the device has no events,
  extracting the h_nextn rows to host memory", llama-context.cpp:2090-2092; seen in prof+nl/server.log) and `dev_rows` is false
  (speculative.cpp:1653). The merged catch-up must handle the host-rows path on the 27B. Adding meta-backend events (per-simple-backend event
  arrays) would enable the device path, but alone it saves only ~0.1-0.3 ms/pass.
- **For r2 item 12(b) (copy-queue probe):** item 1 step 0 above answers the cheaper half of the same question (does the copy engine help or
  hurt small transfers) with the existing probe binary; run them in the same job.

---

## Order, seats, and what I did not check

| # | Item | Model | Bit-identical | Effort | Gain (estimate, own ABAB first) | Seat |
|---|---|---|---|---|---|---|
| 1 | copy engine off for small copies (probe -> env -> kernel copies) | 27B (+FN) | yes | S, then M | 27B +2.3-3.1 % if the probe wins, else 0 | step 0 with r2-audits or b50-linkstall; step 2 Opus high |
| 2 | one-kernel exchange tail (a, b, c) | 27B | yes | S / M / S-M | +1.5-2.5 % together | Opus medium (or with r2 item 6's branch) |
| 3 | L2 prefetch in idle windows | both | yes | M | 27B +1.2-1.9 %, FN +1.2-2.3 % | Opus medium, bench first |
| 4 | Flash-Next tensor split probe | FN | n/a (quality gate) | S, then M-L | -5 % to +12 % | r1-flagsweep-fn (flags only) |

Item 2(a) is the cheapest sure win (about 10 lines, existing kernel). Item 1 step 0 and item 3 step 0 are short no-model GPU jobs that decide
whether the rest is worth coding. Items 1 step 2, 2 and 3 are C++ scope (wiring in the SYCL backend and the scheduler) and need the lead's OK
on that point; every switch defaults to off.

Not verified by me: the B50's L2 size and whether prefetched lines survive until the mat-vec (item 3 step 0 measures it); which UR adapter the
frozen image uses (v1 or v2; `SYCL_UR_TRACE=1` in step 0); that the add-fused and unfused RMS paths are bit-identical in practice (same template
and work-group size in the code, the greedy check proves it); how the meta backend composes CPU-computed experts with split partial sums
(item 4 step 0 shows it). The UR env names come from the 0.12.0 adapter libraries on the host, not from the frozen image. All code sources are
our tree or MIT llama.cpp; nothing is ported from licence-unclear code.
