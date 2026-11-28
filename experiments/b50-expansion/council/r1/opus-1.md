# Council r1, member 1 (Opus): decode kernels, GPU-to-GPU exchange, MTP draft path

Read-only pass, 2026-11-14 ~10:00Z. No GPU, no jobs. Sources: ITERATIONS.md to 08:50Z, BACKLOG-ENGINE.md,
INTEGRATION-PLAN.md §1/§5/§10/§11, the LIVE-TEST-RUNBOOK claim sheet, b50-lead STATUS (last 60 lines), and b50-link's
existing 27B per-op profile (`agents/b50-link-runs/s3-iq4nl/prof+nl/prof-1.tsv`, job 0511: -sm tensor, MTP n=2,
IQ4NL_NCOLS=1, 80 verify passes). Code was read on master (`engine/llama`) and on branch iq4reorder (`../autoengine-iq4ro`).

Not repeated here (already done, in flight, or rejected): graph replay (021), `-bs` (021b), B50LINK=2 and its stall fix
(b50-linkstall), IQ4_NL/IQ4_XS reorder for plain GEMVs (iq4reorder f5d1c0c), BF16 ncols (bf16nc), Q6_K ncols (q6k, low
value), DFlash2, p-min re-sweep (S2.4), blk.64 on GPU0 (S2.2), wide verify rows (S2.3), TEAL, fp16 exchange words.

## Premise check: on the 27B, kernel time is the cost, not the exchange

Per 3-row verify pass on dev0 (dev1 is the same within 1 %), from prof-1.tsv. The profile syncs per op, so these are
device times:

| Item | ms per pass | Note |
|---|---|---|
| Wall pass time, unprofiled (0511 nl arm / nl+xchg arm) | 87.5 / 85.3 | B50LINK unset / =2 |
| Kernel time, all ops (rows1 + rows3 classes) | 78.1 | 1,310 kernels per pass per card |
| Mat-muls of the 3-row verify | 59.5 | weights ≈ 8.3 GB per card; at 200 GB/s ≈ 41.5 ms |
| Mat-muls of the 1-row draft steps (2 per pass) | 10.2 | of which the shared Q6_K LM head = 2 × 2.57 = 5.1 |
| Everything else (norms, adds, state copies, FA, ...) | 8.4 | |
| Exchange (130 allreduces) | ~5-8 | b50-link null-exchange ceiling (0501) |

So about 90 % of the pass is GPU kernel time, and 89 % of that is mat-vec. Achieved bandwidth by class (3 rows):
q5_K fused gate+up 61.3 MB / 307 µs = **200 GB/s**; q5_K down 201 GB/s; Q6_K LM head 203 GB/s. Against that:
iq4_xs fused gate+up 47.3 MB / 430 µs = **110 GB/s (12.0 ms per pass)**; iq4_xs down 105 GB/s (4.3 ms); iq4_nl 40 GB/s
(5.1 ms); small q5_K/q6_K shapes (3072×5120, 5120×3072) 132-147 GB/s. B50 peak is 224 GB/s.

The exchange has ~5-8 ms left and B50LINK=2 (+linkstall) already targets it. **The remaining 27B levers are the IQ4
mat-vecs and the draft step.** That is where ideas 1, 2 and 4 go. One caveat: the `rows2` class (~690 ms in total, a
q5_K fused call at 2.7 ms vs 0.31 ms at 3 rows) looks like a first-use or JIT cost (one large call per shape), not a
steady-state path. I did not count it; whoever runs the next profile should check it (cold start is member 4's area).

Gains below are converted with t/s ∝ 1 / pass time, so a saving of x ms gives 87.5 / (87.5 − x); acceptance is unchanged
unless stated otherwise.

---

## 1. Reordered fused gate+up GLU for IQ4_XS (the iq4reorder branch misses the biggest IQ4 block)

**Problem.** The single largest inefficient item in the 27B pass is `MUL_MAT+fused2 iq4_xs 5120x8704`: 28 calls per pass,
430 µs each, **12.0 ms per pass at ~110 GB/s** (q5_K pairs run the same shape at 200 GB/s). These pairs take
`ggml_sycl_mul_mat_glu_mmvq_plain` (plain AoS layout). On the iq4reorder branch, `ggml_sycl_mul_mat_glu_fused`
(ggml-sycl.cpp ~5518) still sends IQ4_XS pairs to the plain kernel, because `reorder_pair` is only q4_K / q5_K. The plain
kernel declines reordered weights. Weights are reordered lazily on the unfused mmvq path, so these 28 tensors most
likely **never get reordered**. GGML_SYCL_IQ4_REORDER=1 then helps only the unfused iq4_xs (~7.4 ms) and iq4_nl
(5.1 ms), and the 12 ms block stays at 110 GB/s. AE-PORTS.md already warns about this interaction: "measure ... before
claiming".

**Change (wiring only, on top of iq4reorder):**
- `mmvq.cpp` `ggml_sycl_mul_mat_vec_q_glu_reorder()`: add
  `case GGML_TYPE_IQ4_XS: return mul_mat_vec_q_glu_reorder_ncols<GGML_TYPE_IQ4_XS, 1,2,3,4,5,6,7,8>(...)`. The port
  already provides `reorder_vec_dot_q_sycl<GGML_TYPE_IQ4_XS>` (vecdotq.hpp:2023) and
  `reorder_vec_dot_shared_weights<IQ4_XS>` (vecdotq.hpp:395).
- `ggml-sycl.cpp` `ggml_sycl_mul_mat_glu_fused()`: make `reorder_pair` true for same-type IQ4_XS when
  `g_ggml_sycl_iq4_reorder` is set. The existing `opt_for_reorder` calls then install the layout.
- Mixed pairs (iq4_xs gate + q5_K up; by the GGUF mix ~7 of 30 layers) stay on the plain kernel in step 1. A two-type
  reorder template would be new kernel code; only do it if step 1 shows the reordered fused kernel is much faster.

**Expected gain.** About 23 of the 28 pairs are same-type, so ~9.2 ms per pass is addressable. At 150-200 GB/s that
becomes 5.1-6.8 ms, a saving of **2.4-4.1 ms per pass, +2.8-4.9 % on the 27B (≈ +0.7-1.2 t/s @4K)**. This adds to
whatever iq4reorder gives on its own. Flash-Next: none (no IQ4_XS dense GLU on the GPU).
**Effort** S (two dispatch edits plus instantiations; compile time grows by 8 ncols variants). **Risk** low-medium:
upstream measured the IQ4_XS reorder at only 1.2-1.5x on plain GEMVs, so the gain could land at the bottom of the range.
Summation order changes, so outputs are not bit-identical.
**Test.**
1. `test-backend-ops -o MUL_MAT -b SYCL0/SYCL1` with GGML_SYCL_IQ4_REORDER=1. Add `test_mul_mat_vec_fusion` cases for
   IQ4_XS, SWIGLU, m=8704, k=5120, n=1..8 (the struct exists; tests/test-backend-ops.cpp:13197 has one IQ4_XS case at
   other sizes). All must pass with 0 and 1.
2. Under `GGML_SYCL_DEBUG=1`, the 27B load log shows `fused with gate + GLU` for IQ4_XS pairs on the reorder path.
3. Op profile (GGML_SYCL_OP_PROFILE=1): fused2 iq4_xs < 300 µs per call.
4. 27B ABAB on the frozen config (iq4reorder on, this patch 0 vs 1): ≥ +2.5 % @4K in both pairs, G2 pass, smoke ≥ 9/10.

## 2. Trimmed (and requantized) MTP draft head under tensor split

**Problem.** Every 27B draft step multiplies by the full shared Q6_K LM head (5120×248320, 1.04 GB, split 50/50): 2.57 ms
per step per card, **5.1 ms per pass**, half of all draft mat-vec time. The trim (LLAMA_MTP_DRAFT_VOCAB=98304, PR #31037)
is skipped under tensor split since 017a (`GGML_ASSERT(size % chunk_size_full == 0)`, ggml-backend-meta.cpp:1709). Under
tensor split the draft also loses backend sampling (llama-context.cpp ~2196: "backend sampling not supported with
SPLIT_MODE_TENSOR"; the 0511 log shows "backend offload failed ... using CPU sampler"). So each draft step also copies
1 MB of logits to the host (half from GPU1 over its 6.8 GB/s link) and runs top-k 10 over 248,320 floats on a loaded
CPU while both GPUs sit idle.

**Change.**
- `src/llama-model.cpp` trim fill (~2302): the meta buffer's get_tensor only takes whole chunks on a split axis
  (`chunk_size_full = nb[axis+1]`, the whole tensor for axis 1). Read the whole head once (1.04 GB of transient host RAM at
  load; MemAvailable ≥ 44 GB) and take the first K rows, instead of a K-row partial get.
- Trim creation (~2173): when `head->buffer` is a meta buffer, give `mtp_head_trim` the same split state as `output`
  (axis 1). The rule lives in llama's tensor-split-state callback (match by name), and `mtp_head_trim_mask` is MIRRORED.
- `src/models/qwen35.cpp:639-644` (and qwen35moe.cpp:709): under split mode, skip the in-graph `ggml_pad` + mask `add` on
  the split logits. Return the K-wide logits instead, and in llama-context's logits copy fill columns K..n_vocab with
  -INF on the host when `t_logits->ne[0] < n_vocab` (~150k floats, ~20 µs). This avoids teaching the meta backend PAD on a
  split axis.
- Optional: LLAMA_MTP_DRAFT_TYPE=q4_0 (already implemented) puts the trimmed copy on the Q4_0 reorder path.

**Expected gain.** Trimmed Q6_K split over both cards: 98304×5120×6.56/8 / 2 = 206 MB per card ≈ 1.03 ms per step, a
saving of 1.54 ms per step. With q4_0 it is 141 MB ≈ 0.71 ms, a saving of 1.86 ms. The draft's D2H and CPU top-k shrink by
60 % as well (est. 0.3-0.5 ms per step). Total 3.7-4.7 ms per pass, **+4.4-5.7 % on the 27B** if acceptance holds (005b:
the same trim gave the 9B +16 %). Flash-Next (layer split, separate MTP GGUF, head 2560×248320 on GPU0): a **zero-code
A/B** of `LLAMA_MTP_DRAFT_VOCAB=98304` (+`LLAMA_MTP_DRAFT_TYPE=q4_0`). Est. 2.3-3.2 ms of a ~119 ms pass, ≈ +2-2.7 %.
First check that the load log says "MTP draft head trimmed to", which needs the nextn layer index > n_layer in the draft
GGUF. The env is read for every model loaded, so it may also trim the target; watch GPU1 headroom.
**Effort** M for the 27B (three files, C++ wiring); S for Flash-Next (env). **Risk** medium: the meta-backend split-state
naming, and acceptance loss on rare high token ids (non-English text). The verify step is exact, so output quality cannot
change.
**Test.**
1. The 27B loads with tensor split + trim and logs the trimmed size.
2. Greedy 3 × 512 tokens are **byte-identical** with trim on vs off (the verify step is exact; the li72 MUST-test
   harness exists), with the MTP head on.
3. Acceptance within −0.03 of the 0.58 baseline on the ae-speed prose and on a code prompt.
4. 27B ABAB @4K ≥ +3 % in both pairs, smoke ≥ 9/10.
5. Flash-Next: the same, on the C1 protocol (prewarmed, ABAB).

## 3. Fold the DeltaNet state gather into GATED_DELTA_NET (bit-identical)

**Problem.** For every DeltaNet layer and every graph, `llm_graph_context::build_rs()` (llama-graph.cpp:4244) runs
`ggml_get_rows(states, s_copy)`. qwen35.cpp:386 calls `build_rs` without a `get_state_rows` getter, so the full SSM state
is gathered even for one sequence. The 0501 debug log confirms the shapes: `cache_s_l*` gathers of 393,216 f32
(1.57 MB per card) and 15,360-float conv-state gathers, with `rs_s_copy` ne = [1]. In the profile, GET_ROWS costs
**116 calls, 2.12 ms per pass per card** (18 µs each). The gathered copy is read once by the GDN op and then dropped. The
rollback snapshots (llama-memory-recurrent.cpp:198) only change which row `s_copy` points at.

**Change.** A backend-only fusion in `ggml-sycl.cpp` graph_compute, next to the existing GDN + CPY cache fusion:
recognise `GET_ROWS(states, ids)` → (RESHAPE) → `GATED_DELTA_NET.src[state]` when the gathered tensor has no other
consumer, and pass the source base + ids pointer into the GDN kernel's state load (`gated_delta_net.cpp`: state row =
`ids[seq]`). No graph or API change; the CPU path and other backends are unchanged. Conv-state gathers (61 KB, at the
launch floor) can follow the same pattern into SSM_CONV, but start with the SSM state.
**Expected gain.** Removes ~3.1 MB of copy traffic plus one launch per DeltaNet layer: 1.5-2.1 ms per pass, **+1.7-2.4 % on
the 27B**. Flash-Next has DeltaNet-style layers too (ssm_alpha/beta in the GGUF), so a small gain there.
**Effort** S-M (one fusion matcher plus an index parameter in one kernel; C++ kernel wiring). **Risk** low: it is a pure copy
elimination, so the output must be **bit-identical**.
**Test.**
1. New `test_gated_delta_net_state_gather_fusion` modelled on `test_gated_delta_net_cache_fusion` (test-backend-ops.cpp:5261):
   ids identity, a non-identity row (the rollback case) and n_seqs 1/2; SYCL vs CPU exact.
2. 27B greedy 3 × 512 byte-identical, fusion on/off, MTP head on (partial accepts exercise the rollback rows).
3. Op profile: GET_ROWS of `cache_s_l*` disappears.
4. 27B ABAB ≥ +1.5 % @4K.

## 4. Exact-shape dispatch sweep for the 27B's per-card mat-vec shapes (zero code first, planner-owned)

**Problem.** After ideas 1-3, the next inefficiencies are the small per-card shapes at 3 rows: q5_K 3072×5120 (132 GB/s,
3.0 ms per pass), q5_K 5120×3072 (146 GB/s, 2.4 ms), q6_K 3072×5120 (147 GB/s, 2.1 ms), q5_K 5120×5120 (188 GB/s, 2.7 ms),
iq4_xs 5120×{5120,6144} (~1.8 ms). The dispatch between XMX (`can_use_xmx_batch`, q5_K/q6_K from 2 columns,
`GGML_SYCL_XMX_MAX_COLS` / `GGML_SYCL_XMX_GLU_MAX_COLS`), reorder MMVQ ncols, ESIMD DMMV (1 column) and `rows_per_sg` was
tuned on a B70 (mmvq.cpp:47-62, `Q4_K_MMVQ_ROW_PAIR_MIN_NROWS`). Our per-card shapes come from halving under tensor split,
on a B50 with half the bandwidth and fewer Xe cores. Nobody has checked which path wins for these shapes on our hardware.
**Change.**
- Step 1, no code: `test-backend-ops perf -o MUL_MAT` on SYCL0 for exactly the 27B per-card (type, m, k) list from
  prof-1.tsv, at n = 1, 2, 3. Sweep the existing knobs: GGML_SYCL_XMX_MAX_COLS ∈ {0, 2, 4, 8}, XMX_GLU_MAX_COLS, ESIMD
  on/off, PRIORITIZE_DMMV. Record GB/s per shape.
- Step 2: if one global env setting wins, put it in the 27B measured_best env (rules.json, ae-plan in Rust).
- Only if winners differ per shape: a small per-(type, nrows, ncols) override table read at init. That is C++ wiring;
  the table can be generated by a Rust tool from the sweep.
**Expected gain.** 0-3 ms per pass: if the small shapes reached 185 GB/s, ~2.5 ms is saved (**up to +3 %**). Honest prior:
about half of that.
**Effort** S (one ~15-min GPU job; env change). **Risk** low: env-only paths are already shipped and tested; quality checks
via G2. Overlaps research-2 #1/#7 (L0/UR env sweep) only in spirit; this one is per-kernel and can share the job slot.
**Test.** The sweep table itself (GB/s per shape, three repeats, CV < 3 %); then a 27B ABAB of the winning env ≥ +1.5 %
@4K, G2 pass, smoke ≥ 9/10.

## 5. Draft steps without host round trips (measure first, then a device top-k under tensor split)

**Problem.** Wall time minus kernel time is ~9.5 ms per pass (87.5 − 78.1), or ~7.2 ms with B50LINK=2. Each pass runs
3-4 separate decodes (verify, MTP catch-up, draft 1, draft 2). Each draft decode ends in a full GPU drain, a 1 MB logits
D2H, a CPU top-k over 248k, and a new graph build. Both GPUs idle during that. I estimate this host work at 1-2 ms per
draft step, but it has not been measured. Note that idea 2 shrinks the D2H and CPU part by 60 %.
**Change.**
- Step 0, no code: one 27B run with the existing timing: the server's per-phase timers plus the b50-link host-wait
  counters, B50LINK=2. Split the per-pass gap into graph build, D2H, sampling and submission. **Go only if the draft-step
  host work is ≥ 2 ms per pass.**
- Step 1: under tensor split, allow the draft's top-k-only backend sampler. Each card runs top-k 10 over its vocab shard
  (ids offset by the shard start), the host merges 2 × 10 candidates, and the D2H is 160 B instead of 1 MB. Files:
  `llama_context::set_sampler` (llama-context.cpp ~2196, the TENSOR refusal) and the meta backend's split rule for
  TOP_K/ARGSORT on an axis-0 split. Keep the CPU path as the fallback.
- Step 2, only if step 1 pays: build both greedy draft steps as one graph (device argmax → `get_rows(tok_embd)` → MTP
  block → head). That removes one drain and one graph build per pass. This is C++ in common/speculative.cpp + qwen35
  MTP graph, so it needs the owner's OK.
**Expected gain.** Step 1: 0.5-1.5 ms per pass (+0.6-1.7 %); step 2: another 1-2 ms (+1-2.3 %). Flash-Next: step 1 does not
apply (layer split already allows backend sampling; check that it is on for the draft context).
**Effort** S (step 0), M (step 1), L (step 2). **Risk** medium: meta-backend op coverage; with sampling (temp > 0), the draft
must sample like before (top-k 10 + the target's temp), so the merged candidates must keep probabilities.
**Test.** Step 0: the gap table. Step 1: greedy 3 × 512 byte-identical vs the CPU draft sampler, acceptance unchanged ±0.01,
ABAB ≥ +1 %. Step 2: same, plus a sampling-mode run (temp 0.7, fixed seed) checking that the acceptance distribution
matches.

---

## Suggested order and combined estimate (27B, @4K, today 25.1 claim / 26.2 at low load)

1. **Idea 1** right after iq4reorder compiles (same GPU job: test-backend-ops + ABAB).
2. **Idea 2**: the Flash-Next env A/B first (no code), then the 27B wiring.
3. **Idea 3** (bit-identical, safe to stack).
4. **Idea 4** sweep (one job; can run while 2-3 are being coded).
5. **Idea 5** step 0 only; continue only past its gate.

Ideas 1-4 together save roughly 8-12 ms of an ~86 ms pass. Stacked with iq4reorder's own ~5-8 ms (iq4_nl + unfused iq4_xs)
and B50LINK=2, the 27B pass would be ~65-72 ms: **≈ 29-32 t/s @4K, lossless**. The per-op budget above says that is
close to the bandwidth floor for the verify (≈ 41.5 ms of weights + ~7 ms of drafts + ~8 ms of small ops + exchange). Going
past ~33 t/s on the 27B needs fewer bytes per accepted token (acceptance and draft length, S2.4), not faster kernels.

Flash-Next: my area gives it only idea 2's env A/B and a little from idea 3. Its decode is CPU-expert and page-cache bound
(members 3 and 4).
