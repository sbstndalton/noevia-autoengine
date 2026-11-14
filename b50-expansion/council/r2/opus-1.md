# Council r2, member 1 (Opus): decode kernels, GPU-to-GPU exchange, MTP draft path

Read-only pass, 2026-11-14 ~10:25Z. No GPU, no jobs, no edits outside council/r2. Sources: council/r1/VERIFIED-PLAN.md and
r1/opus-1.md, b50-lead STATUS (last 60 lines) and INBOX (r1 worker reports to 10:20Z), ITERATIONS.md, BACKLOG-ENGINE.md,
INTEGRATION-PLAN.md §10-§12, PORT-CANDIDATES.md, DRIVER-FIXES.md, WICI-TRANSPORT-IDEAS.md, the LIVE-TEST-RUNBOOK claim sheet,
the 27B per-op profile `agents/b50-link-runs/s3-iq4nl/prof+nl/prof-1.tsv` (job 0511, 80 verify passes, -sm tensor, MTP n=2),
the b50-link relay stats in its run logs, and code on master 2a55a25 (`autoengine/engine/llama`) and `rust/b50-link`.

**Not repeated (done, in flight or rejected):** everything in r1 VERIFIED-PLAN items 1-14 and its rejected list (IQ4_XS glu
reorder = autoengine iq4glu, prefill exchange pipeline = r1-prefill-xchg, KV-once FA = r1-kv-once, draft-head trim under
tensor split, GDN state GET_ROWS fold, shape/env sweeps, host-gap measurement, device top-k under tensor split and both draft
steps in one graph [held]); B50LINK=2 and linkstall; graph replay; `-bs`; device spin rings over host memory, peer push, IPC
allreduce, cross-device event waits (INTEGRATION-PLAN §11, DRIVER-FIXES 1-3); fp16 exchange words; DFlash2; Q6_K ncols;
fused ADD+RMS_NORM+MUL (in tree); merged qkv+z weights from the converter (Flash-Next already has them, qwen4exp.cpp:234).

Every number below is per 3-row verify pass on dev0 from prof-1.tsv (dev1 within 1 %). The profile syncs per op, so
tiny-kernel costs are an upper bound; I discount them 30-50 % in the gain ranges. Gains are converted as 86 / (86 - x).
Pass time today ~86-87 ms (25.1 t/s claim @4K). None of these gains may be stacked or quoted before their own ABAB.

---

## 1. Merge the MTP catch-up decode with draft step 1 (3 MTP decodes per pass -> 2)

**Problem.** Each spec round runs three separate MTP decodes on ctx_dft: the catch-up in
`common_speculative_impl_draft_mtp::process()` (common/speculative.cpp:1700-1800, called from server-context.cpp:4810
right after the target decode, over the whole verify batch, no logits), then draft step 1 and draft step 2 in `draft()`.
The profile shows it: the MTP block's q6_K fused gate+up runs 3 calls/pass at rows3 (catch-up) and 2.2 calls/pass at rows1
(the drafts). The server marks this itself: `TODO: avoid restoring the draft context and re-evaluating the drafted tokens
[TAG_SPEC_AVOID_DRAFT_REEVAL]` (server-context.cpp:4803). Draft step 1's input row (h of the last accepted target position,
the newly sampled token) is known at the same moment as the catch-up rows, because both need only the verify output and
the acceptance result. Today the catch-up also always evaluates all 3 verify rows, including the rejected ones that
`draft()` then removes with `seq_rm`.

**Change** (C++ wiring in the spec driver, no kernel or graph code; switch `LLAMA_MTP_MERGED_CATCHUP=1`, default off):
- `process()`: in merged mode, for a generation pass (token batch, no embeddings, n_seq == 1 at first), store the batch
  and the h rows (the `dev_rows` path already keeps them on the device) and return without decoding. Prompt batches,
  image chunks (server-context.cpp:953) and the old mode keep today's code.
- `draft()`: when a stored batch exists, `seq_rm` from the first stored position, then build ONE batch: the accepted rows
  only (token k paired with h_{k-1}, the first with `pending_h`), plus the draft-1 row (h_last_accepted, x_new) with
  `output = true`. Its logits are draft token 1; draft step 2 runs as today.
- Keep the semantics exact: every MTP KV row is still computed from the TARGET h (the reason for the re-eval), and the
  draft-1 row is the same (h_p, x_{p+1}) pair the next catch-up would have recomputed. The acceptance count comes from
  `common_speculative_accept()` (speculative.cpp:3196), which runs before the next `draft()`.
- Composes with PORT-CANDIDATES #4 / plan S2.5 (KV-only catch-up, #31750, MIT): with the out_ids crop, the non-output rows
  skip the MTP FFN and only the draft-1 row pays for FFN + head.

**Expected gain.** Saved per pass: one 1-row MTP layer weight pass (q6_K: fused gate+up 373 µs + down 192 + eh_proj 208 +
q/gate 125 + o/k/v ~130 ≈ 1.03 ms per card), ~40 small kernels of that decode (~0.2-0.3 ms), ~5 rows1 allreduces at 29.5 µs
(0.15 ms), and one decode's fixed host cost (graph build, input set, sync; r1 item 2(d) measures it, I assume 0.5-1.5 ms).
The merged batch has a+1 <= 3 rows instead of today's fixed 3, so it costs no more than today's catch-up plus the 1-row head.
**27B: 1.9-3.0 ms of 86 ms ≈ +2.2-3.6 %.** Flash-Next: its MTP block is a QSA MoE block, so one MTP decode costs more than
on the 27B; I estimate +2-4 % but the number needs r1 item 2's Flash-Next profile (MTP-block ms per decode).
**Effort** M (two files, ~150 lines). **Risk** medium: position/`pending_h` bookkeeping, p-min early stops (0-2 drafts),
server checkpoint/restore of the draft memory (server-context.cpp:2931-3012, 3964). The verify is exact, so greedy target
output cannot change; draft logits now come from a 1-4-row batch, so acceptance may move by noise.
**Files.** `common/speculative.cpp` (`common_speculative_impl_draft_mtp::process`, `draft`, new stored-batch fields);
`tools/server/server-context.cpp` (only if the call order needs the acceptance count earlier; it should not).
**Test.**
1. Counter in the impl (`n_dft_decodes`, logged with the existing spec stats): 3.0 -> 2.0 decodes per pass on the 27B.
2. Greedy 3 x 512 byte-identical, switch 0 vs 1, MTP on (li72 MUST harness); also with p-min on (variable draft length).
3. Acceptance per position within ±0.02 of switch 0 on ae-speed prose and a code prompt; sampling run (temp 0.7, fixed seed):
   acceptance distribution within run-to-run noise.
4. A cancel mid-generation and a 32K prompt then a short follow-up request (checkpoint path) give the same text as switch 0.
5. 27B ABAB @4K >= +2 % in both pairs, smoke >= 9/10, G2 pass; then Flash-Next C1 ABAB >= +2 %, inside its A/A floor.

## 2. DeltaNet front-end fusion on the 27B: slot order once per graph, one conv kernel, l2 norm in the GDN kernel

**Problem.** Each of the 48 DeltaNet layers spends 7-8 tiny launches per card around the 1-D conv, outside r1 item 12
(which removes the state GET_ROWS only). From prof-1.tsv, per pass (48 of the 57 calls/pass are verify, the rest prefill):

| Op (calls per verify pass) | µs each | ms/pass | Source in the graph |
|---|---|---|---|
| CONCAT rows5120 (48) | 25.1 | 1.20 | `build_conv_state` concat(conv_states, transpose(qkv)) (delta-net-base.cpp:446-470) |
| SET_ROWS rows3 (48) | 13.2 | 0.63 | rollback windows into the conv slots (`build_conv_state_store`, llama-graph.cpp:4309-4370) |
| ARANGE + SCALE(scale_bias) + CPY(cast I32) (3 x 48) | 5.5 / 5.5 / 7.0 | 0.87 | `s_slot_rev`, rebuilt per layer although it is the same K-entry constant for every layer |
| SSM_CONV+fused1 (48) | 7.4 | 0.36 | reads the concatenated conv_input |
| RMS_NORM+SCALE rows8 (2 x 48) | 8.6 | 0.83 | `build_gdn_l2_norm` for q and k (models.h:14, qwen35.cpp:428-429) |
| **Total** | | **3.89** | |

The concat is 4.5x the 5.5 µs launch floor: it reads a transposed view (stride = row size) for 3 new columns of 5120
channels. `ggml_sycl_l2_norm_batch_fused` (ggml-sycl.cpp ~5640) cannot help: it is for the L2_NORM op and returns 0 when
`device_count != 1`.

**Change**, three steps, each its own switch and gate:
- (a) Bit-identical, graph code only: make `s_slot_rev` one input of `llm_graph_input_rs` (set from the host in
  `set_input`, K int32 values, like `s_copy`), instead of ARANGE -> scale_bias -> cast per layer
  (`build_conv_state_store`, llama-graph.cpp:4340-4345). Layer split copies the input once per device split; tensor split
  mirrors it. Switch `LLAMA_RS_SLOT_INPUT`.
- (b) Bit-identical kernel fusion in `ggml-sycl.cpp` graph_compute, next to the GDN+CPY fusion: match
  {CONCAT(conv_states, transposed qkv), SET_ROWS(windows of the concat), SSM_CONV(+its fused op)} with the concat having no
  other consumer, and run one kernel per layer: per channel load the d_conv-1 state taps and the n new values, write the
  conv output with the SAME tap order as `ssm_conv`, and write the Kw rollback windows straight into the slot rows. New
  file `ggml/src/ggml-sycl/ssm_conv_fused.cpp`, switch `GGML_SYCL_CONV_FUSE`. If r1 item 12 folds the conv-state
  GET_ROWS, take the state row through the same ids pointer.
- (c) Not bit-identical: fold the q/k l2 norm into the GDN kernel's q/k load (`gated_delta_net.cpp`, 128-float sub-group
  reduction per head) and drop the 96 RMS_NORM+SCALE launches. Switch `GGML_SYCL_GDN_L2_FUSE`; full 27B quality gate.

**Expected gain.** (a) 0.87 ms, (b) ~1.7 ms (2.19 ms out, one ~10 µs kernel x 48 = 0.48 ms in), (c) ~0.8 ms. With my 30-50 %
discount for the per-op sync: **(a)+(b) ≈ 1.3-1.8 ms = +1.5-2.1 %; with (c) ≈ 1.7-2.4 ms = +2.0-2.9 % on the 27B.**
Flash-Next: its DeltaNet layers use `build_conv_state_at` and the same store, so (a) applies (small; its layers are on GPU0).
**Effort** (a) S, (b) M, (c) S-M. **Risk** low for (a)/(b) (copy and index elimination; the outputs must be bit-identical),
medium for (c). Coordinate with r1 item 12 (same graph_compute region); do (a) first, it touches no kernel.
**Files.** `src/llama-graph.cpp` (`build_conv_state_store`), `src/llama-graph.h` (`llm_graph_input_rs`),
`ggml/src/ggml-sycl/ggml-sycl.cpp` (graph_compute matcher), new `ssm_conv_fused.cpp`, `gated_delta_net.cpp` (step c),
`tests/test-backend-ops.cpp` (new fusion case modelled on `test_gated_delta_net_cache_fusion`: channels 5120, d_conv 4,
n 1..4, K 3, n_seqs 1/2).
**Test.** test-backend-ops SYCL vs CPU, exact for (a)/(b); op profile shows CONCAT/ARANGE/CPY rows1/SET_ROWS rows3 gone at
decode; greedy 3 x 512 byte-identical for (a)+(b) with MTP on (partial accepts exercise the rollback slots); ABAB @4K >= +1.5 %
for (a)+(b), and (c) as its own ABAB >= +0.8 % with G2 pass and smoke >= 9/10.

## 3. Same-input mat-vec pairs on the 27B (qkv + z, beta + alpha, K + V): one launch per pair, no weight change

**Problem.** Per DeltaNet layer each card runs four mat-vecs over the same input: qkv (5120x5120 per card), z (5120x3072),
beta and alpha (q8_0 5120x24 each). The small ones run far below the 200 GB/s the 8704-row shapes reach: z on q5_K is
74.3 µs for 10.8 MB = **145 GB/s** (32 calls, 2.38 ms/pass), on q4_K 62.4 µs (0.63 ms), on iq4_xs 89.4 µs (0.45 ms); the
5120x24 pair is 96 launches at 10.2 µs (**0.98 ms**), pure launch cost. The attention layers' K and V (q8_0 5120x512) are
another 21 launches at 22.7 µs. Merged weights are not an option under tensor split: a naive half split of [qkv | z] gives
card 0 the wrong heads, which is why this must be a runtime fusion on each card's own shard.
**Change.** A pair fusion in `ggml-sycl.cpp` graph_compute, built from `ggml_sycl_mul_mat_glu_fused` (:5518) without the GLU:
two MUL_MATs with the same src1, the same weight type, no split buffer, f32 contiguous outputs, the first output unused
before the second node. One activation quantization, one launch over rows [0, n_a + n_b), two dst pointers. Reuse the
existing per-type paths (XMX pair for q5_K/q6_K from 2 columns, reorder MMVQ pair for q4_K/q5_K, MMVQ for q8_0) so each
output row uses the same arithmetic as the unfused kernel. In `models/qwen35.cpp` (`build_qkvz` :236, `build_layer_attn_linear`
:353-372) build beta and alpha back to back, so the matcher only skips view/reshape nodes. Mixed-type pairs stay unfused.
Switch `GGML_SYCL_MM_PAIR`, default off.
**Expected gain.** z moves from ~145 to ~190-200 GB/s where its type matches qkv (I could not count same-type layers from
the profile; I assume 75 %): ~0.8-1.0 ms; beta+alpha 48 launches saved: ~0.4 ms; K+V ~0.1-0.2 ms. **1.0-1.6 ms ≈ +1.2-1.9 %
on the 27B.** Flash-Next: none on the trunk (already merged); check its MTP block.
**Effort** M (one matcher, pair variants of 3 kernel templates). **Risk** low-medium; bit-identical if the pair kernel reuses the
single kernel's per-row code, which the test checks.
**Files.** `ggml/src/ggml-sycl/ggml-sycl.cpp`, `mmvq.cpp` (pair entry next to `ggml_sycl_mul_mat_vec_q_glu_reorder`), the XMX
glu file, `src/models/qwen35.cpp` (build order only), `tests/test-backend-ops.cpp` (pair cases: q5_K/q4_K/iq4_xs 5120x{5120,3072},
q8_0 5120x{24,512}, n 1..4).
**Test.** Step 0 (no code, one GGUF read with `rust/ae-plan` gguf.rs): count same-type (qkv, z), (beta, alpha), (K, V) pairs
in the 27B; go only if >= 30 qkv/z pairs. Then test-backend-ops: fused output byte-equal to the unfused SYCL output; op profile:
z calls gone and the pair kernel >= 185 GB/s; greedy 3 x 512 byte-identical; ABAB @4K >= +1 % in both pairs.

## 4. b50-link relay without the host memcpy (one imported staging buffer seen by both contexts)

**Problem.** With B50LINK=2 the GPU-to-GPU path is: D2H into `out_i` (context i) -> the relay thread
(`relay_loop`, rust/b50-link/src/xchg.rs:128-186) waits for BOTH D2H events -> two `copy_nonoverlapping` of the payload into
`in_j` (context j) -> host-signal both go events -> H2D. The copy sits on the critical path of every allreduce and both GPUs
idle during it (there is no independent work between the row-parallel mat-vec and the residual add). Measured relay stats:
`copy_us=1429979` over 111,107 exchanges and `copy_us=56083` over 4,959: **11-13 µs per exchange** for copy + signal. The
27B decode exchange is 61,440 B at 49 µs per call (130 calls, 6.4 ms/pass in the profile). b50-link's own design note
already names the alternative ("or none if one pinned ring is imported into both contexts", agents/b50-link.STATE.md:35);
it was never built. It is not a device spin and not peer access, so INTEGRATION-PLAN §11 does not exclude it.
**Change.**
- Step 0, Rust probe (`rust/b50-link/src/bin/`, one short job, single-kernel rules from b50-link.STATE.md:240): page-aligned
  host buffer, imported once per driver with `zexDriverImportExternalPointer` (the call behind SYCL `prepare_for_device_copy`;
  get it with `zeDriverGetExtensionFunctionAddress`), then card 0 D2H into it and card 1 H2D from it on their own contexts;
  check data and latency vs today's pair. If the import is per-context only, try importing the same pages into both contexts.
- Step 1: `Xchg::new` allocates one imported staging set; `XchgSlot.inp[j] = out[i]`, the relay copy goes away
  (`copy_nonoverlapping` stays as the fallback when the probe fails). The slot-reuse guard is unchanged: card i rewrites
  `out_i[slot]` only after card j's H2D from it completed, which `arm` already checks.
- Step 2: signal per direction: `go_0` when D2H_1 completes, `go_1` when D2H_0 completes (today both wait for both),
  so the faster card starts its upload without waiting for its own copy's event.
**Expected gain.** 6-11 µs x ~140 exchanges = **0.8-1.5 ms/pass ≈ +1.0-1.8 % 27B decode**, plus less relay CPU time on
the shared CPU. Same bytes, so **bit-identical**. Prefill large messages: same per-message saving, small in relative terms.
**Effort** S-M (Rust, plus pointer wiring in `ggml-sycl/b50link.cpp`). **Risk** medium: stale-data class (li72), so it
needs the existing fault/stall hooks and xchg_sim.rs coverage; driver support for the import is unproven (step 0 decides).
**Files.** `rust/b50-link/src/xchg.rs` (`Xchg::new`, `arm`, `relay_loop`), `zeapi.rs` (extension lookup), `xchg_sim.rs`
(tests), new probe bin, `ggml/src/ggml-sycl/b50link.cpp` (slot pointers). Build on b50-linkstall ad49a5d.
**Test.** Rust lib tests with the mock `Ze`: shared-buffer relay delivers the peer's bytes; per-direction go order; the
STALL_AT/FAULT_AT hooks still fail the same pass. GPU: probe result; greedy 3 x 512 byte-identical B50LINK=2 old vs new;
relay `copy_us` per exchange ~0; ABAB @4K >= +1 % in both pairs, prefill within ±1 %.

## 5. Port the MTP draft-head trim to Flash-Next (qwen4exp)

**Problem.** r1 item 1(d) is blocked by code (r1-flagsweep-fn, 10:15Z): Flash-Next and its MTP draft GGUF are arch
`qwen4exp`, but the trim is created only for QWEN35/QWEN35MOE (llama-model.cpp:2176) and `graph_mtp` never reads
`mtp_head_trim` (qwen4exp.cpp:662: `build_lora_mm(model.output, cur, model.output_s)`). Every Flash-Next draft step
multiplies by the full 2560 x 248,320 head on GPU0. Flash-Next is layer split, so the qwen35 pad + mask form works as is.
**Change.**
- `src/llama-model.cpp` (~2176): allow `LLM_ARCH_QWEN4EXP`. If the head has a scale tensor (`output_s`), trim its first K
  entries too instead of refusing (`!output_s` today). Create the trim only for the model whose MTP graph runs (the draft
  GGUF), so the target does not carry a second head copy on GPU0 (r1-flagsweep-fn's headroom warning).
- `src/models/qwen4exp.cpp` `graph_mtp` (~662): the qwen35.cpp:639-644 branch (trim mm, `ggml_pad`, add the -inf mask).
- Optional, env already exists: `LLAMA_MTP_DRAFT_TYPE=q4_0`.
**Expected gain.** r1's estimate: 2.3-3.2 ms of a ~119 ms pass, **+2-2.7 % Flash-Next decode** if acceptance holds. Step 0
checks the head type from the GGUF header (the bytes per step depend on it) before the estimate is used.
**Effort** S (two files). **Risk** low-medium: acceptance loss on rare token ids (non-English); output quality cannot change
(the verify is exact).
**Test.** Load log has exactly one "MTP draft head trimmed to 98304 of 248320" line, for the draft model; GPU0 free VRAM drops by
at most the trimmed size. Acceptance within -0.03 of 0.60 @4K on prose and on a code prompt; C1 ABAB @4K >= +2 % in both
pairs; Flash-Next quality inside its A/A floor (top-1 0.989, KL 0.0008), smoke >= 8/10.

---

## Order, owners, and what I did not check

| # | Item | Model | Bit-identical | Effort | Gain (estimate, own ABAB first) | Suggested seat |
|---|---|---|---|---|---|---|
| 5 | qwen4exp head trim | FN | target yes | S | +2-2.7 % | Opus medium (fits r1-flagsweep-fn's 1(d)) |
| 2a | slot order as input | both | yes | S | +1 % | Opus medium, with r1 item 12 |
| 1 | merged catch-up + draft 1 | both | target yes | M | 27B +2.2-3.6 %, FN +2-4 % | Opus high (spec bookkeeping) |
| 4 | relay without memcpy | 27B | yes | S-M | +1.0-1.8 % | b50-linkstall or Opus high (stale-data class) |
| 3 | same-input pairs | 27B | yes (target) | M | +1.2-1.9 % | Opus medium, after iq4glu (same dispatch area) |
| 2b/2c | conv fusion, l2 in GDN | 27B | b yes, c no | M | +0.5-1.9 % more | Opus medium, after 2a and r1 item 12 |

Ideas 1, 2 and 3 are C++ scope by the r1 rules (1 is spec-driver wiring, 2b/2c and 3 change SYCL dispatch or kernels):
the lead's OK is needed before coding. Idea 4 is Rust plus pointer wiring. Every switch defaults to off.

Not verified by me: the Flash-Next head type and MTP-block cost per decode (r1 item 2's Flash-Next profile gives the second);
the per-decode host fixed cost in idea 1 (r1 item 2(d)); whether `zexDriverImportExternalPointer` memory is usable from both
separate contexts on these cards (idea 4 step 0); how many 27B layers have same-type qkv/z pairs (idea 3 step 0). The tiny-op
costs in ideas 2-3 come from a per-op-synced profile; the discounted ranges reflect that, and the unprofiled ABAB is the only
number that counts. All code sources are our own tree or MIT llama.cpp (#31750 for the KV-only catch-up composition).
