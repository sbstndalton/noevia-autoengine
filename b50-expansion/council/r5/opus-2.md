# Council r5, member 2 (Opus): prefill, long context and KV cache

Written 2026-11-14 ~20:35Z. Read-only. No GPU, containers or evalq jobs. I read code in the autoengine master working tree
(`engine/llama`, master 045ae33f), the r1-r4 VERIFIED-PLANs and member-2 papers, the last 60 lines of b50-lead.STATUS.md,
ITERATIONS, BACKLOG-ENGINE and the claim sheet. I also skimmed the r5 papers already on disk (opus-1, opus-3, opus-4,
research-1/2) so nothing here overlaps them. Evidence on disk:
- Flash-Next load and timing logs: `state/topkmask/ab/{fit,long,speed}-{off,on}.r1/server.log` (job 0560), `state/fit128k/`
  (job 0513);
- the 27B per-op profile `agents/r1-flagsweep-27b-runs/prof-report.md` (job 0533);
- ITERATIONS rows 045c (hot-expert pin), 0522 (ncm 34), 0513 (fit128k).

Tags: **[M]** measured (cited), **[C]** read in code (file:line), **[E]** my estimate.

**Not repeated:**
- r1: 5 (exchange pipeline), 6 (kv-once, dropped), 7 (sparse verify FA), 10 (pinned overlapped upload), opus-2 #4 (QSA tile skip, held).
- r2: 4 (implicit causal mask), 7 (context-aware ubatch), 10 (MTP window), 11.
- r3: 1 (state path), 3 (Q2_0 grouped GEMM), 4 (layout cells), 6 (NVMe spill), 12 (oneDNN compile ahead).
- r4: 3 (F16 DPAS decode), 4, 5, 10, 11.
- r5: opus-1 #1 (VTune), opus-3 #1 (split timeline), opus-3 #2 (13 layers fully on GPU0).
- KV quantisation and eviction (owner rule); KV offload (not needed below ~200K).

| # | Idea | Model | Gain | Effort | Output |
|---|---|---|---|---|---|
| 1 | One big MoE batch per S prompt tokens, attention run in 1,024-row chunks inside it | Flash-Next | prefill **+50-85 % @63K-128K** at S = 4096 [E from M]; claim only >= +30 % until measured | L | inside G2; attention bit-identical |
| 2 | Draft context ubatch: set the existing `--spec-draft-n-ubatch` from the planner | both (VRAM) | Flash-Next **GPU1 -0.5 to -0.8 GiB @128K** [E from M]; speed unchanged | S | lossless (draft only) |
| 3 | Build the attention and QSA pool masks on the GPU from per-row lengths | 27B, Flash-Next | 27B prefill +1-3 % @128K [E]; needed by #1 | S-M | bit-identical |
| 4 | Long-context yardstick on natural text, plus a Flash-Next long-context per-op profile | both | none directly; honest 128K claims; gates #1 and two held items | S | n/a |

---

## 1. One big MoE batch per S prompt tokens, with the attention chunked inside it (Flash-Next long prompts)

**What the code does [C].**
- A CPU-expert `MUL_MAT_ID` with a batch of 32 rows or more is offloaded to backend 0, that is SYCL0
  (ggml-backend.cpp:1414-1421).
- `llama_context::sched_copy_experts` (llama-context.cpp:3812-3895) reads the ids back with a `ggml_backend_synchronize`
  (:3842), then uploads every expert that has at least one route.
- With 1,024 tokens x 10 routes over 512 experts, nearly every expert gets a route, so **each 1,024-token ubatch uploads all 42
  CPU-expert layers again**. Upload and compute run one after the other.
- `-ub` is capped at 1,024 because the QSA buffers scale with ub x n_kv: the selection mask is [n_kv, ub] F16, the indexer score
  is [n_pool, ub] f32, and `pool_mask` is [n_pool, ub] F16 (qwen4exp.cpp:775, :872-890). That is why r2 item 7 keeps
  n_ubatch x n_kv constant: at 128K it still gives ub 1,024.

**Evidence that the upload is most of the ubatch [M -> E].**
- **Hot-expert pin (045c).** It stops ~20 % of the CPU-expert bytes from being uploaded (102 of 512 experts per layer). Prefill
  went 199.6 -> 233.7 (+17 %).
- **ncm 42 -> 34 (0522).** 19 % fewer CPU-expert layers gave prefill +15 % in both pairs.
- **Both fit an upload share of f = 0.69-0.73** of a 1,024-token ubatch: 1/(1 - 0.2f) = 1.17.
- **Measured prefill:**
  - 3.6K: 221-254 t/s (speed-off), so ~4.0-4.6 s per ubatch, about 2.9 s of which is upload [E];
  - 63K: 215.7 t/s (long-off: 292 s);
  - 128K: 171.4 t/s (fit128k: 763 s). The length-dependent part is ~1.5 s per ubatch on average.

**Change (L, C++ scope).**

When a switch is on, a ubatch of S tokens (4,096 or 8,192) goes through the MoE and dense parts as one batch, so each expert is
uploaded once per S tokens. Each attention layer works on chunks of C = 1,024 rows. Each chunk does what today's ubatch of the same
rows does: same q rows, K/V views up to n_kv_c = pad256(n_past + (c+1)·C), the same mask rows. **So the FLASH_ATTN_EXT calls have
today's shapes and inputs.** The attention compute buffer stays at C x n_kv; only the per-token buffers grow with S.

- `src/llama-graph.cpp`: new `build_attn_chunked(...)`. It stores K/V for all n_tokens (today's `cpy_k` / `cpy_v`), then per
  chunk takes `ggml_view_4d` of q, of K/V (first n_kv_c cells) and of the mask (rows cC..(c+1)C, first n_kv_c columns, strided).
  One FA per chunk, then `ggml_concat` along tokens.
- `src/models/qwen4exp.cpp`:
  - `build_layer_attn` (:1006): the Q/K/V/gate projections stay over all S tokens.
  - `build_qsa_sel` (:808): pooling of the new blocks (`gather_key_gate` ... `scatter_pooled`) runs once over S. Per chunk:
    indexer q rows, `ggml_lightning_indexer` with the chunk's `pool_mask` rows, `ggml_top_k`, `ggml_top_k_mask` (keep sized
    n_kv_c, chunk `tail_idxs` rows), `build_attn_qsa`.
  - Future pools are already hidden from earlier rows by `pool_mask` (llama-memory-hybrid-idx.cpp:907-934), so the
    selection is the same as with ubatch C.
- `src/llama-context.cpp`: `cparams.n_attn_chunk`; `sched_reserve` reserves the chunked graph at n_tokens = S.
- `common/arg.cpp`, `common/common.h`: `--attn-chunk N` / `LLAMA_ARG_ATTN_CHUNK`, default 0 = off = today's graph.
- `common/speculative.cpp`: the MTP catch-up gets S-token target batches. The `n_tokens <= n_batch_tgt` assert holds with
  `-b >= S`. The draft context keeps its own ubatch (idea 2).
- Planner: `rust/ae-plan/src/planner.rs` (`base_config`: Flash-Next `-ub S -b S --attn-chunk 1024`, with S the largest of
  {8192, 4096, 2048} whose VRAM fit passes at the planned context), `ae/planner.py` parity, `rules.json`.
- 27B: an optional arm only (dense FFN; the dequant pass is paid once per S tokens). Run it only if r1-flagsweep-27b's `-ub 2048`
  cell shows >= +3 %.

**Expected gain [E].** Model: ~2.9 s upload plus ~1.4 s compute per 1,024 tokens, plus the measured length-dependent part.
- **S = 4096:** 63K 292 -> ~160 s (**+85 %**); 128K 763 -> ~490 s (**+57 %**).
- **S = 8192, if it fits:** 128K -> ~440 s (+73 %).
- **4K-32K:** the same effect as `-ub 4096` (r1 1(e)), which this replaces at every length. r2 item 7 is not needed if this
  ships.
- **Interactions:** r1 item 10 (pinned, overlapped upload) and r5 opus-3 #2 (13 layers fully on GPU0) shrink the upload share
  first. This item's gain scales with what is left. The levers multiply (fewer uploads x faster uploads), but the estimates
  above do not add. Claim only >= +30 % until measured.

**VRAM [E].** The per-token buffers (hc streams 10,240 wide, MoE intermediates, routing) cost about +0.15 GB per extra 1,024
tokens, so ~+0.45 GB at S = 4096.
- GPU0 has 10.7 GiB headroom at 128K (fit128k), and it is the offload target.
- GPU1 has 1.0 GiB, so 128K at S = 4096 needs idea 2 or r3 item 4(b).
- At S >= 4096 the host-built `pool_mask` alone is 264-528 MiB per context, which is why idea 3 is its stage 1.

**Risk.** Medium-high.
- It restructures the graph of the hottest model file.
- The hybrid memory sees ubatches 4-8x larger (n_new pools up to S/4).
- oneDNN sees new mask strides, so new compile keys (r3 item 12).
- The VRAM fit on GPU1.
- The MoE numerics change with batch width: at ~80 rows per expert the grouped kernel hands over to the library GEMM loop
  (fused-gemm.hpp:79-84). So this goes through G2, not identity.

**Step 0 / gate (no new job).** Go only if one of these shows the upload at >= 50 % of a 1,024-token ubatch:
- r1 1(e) (`e-ub4096`, queued in r1-flagsweep-fn): the model predicts +80-100 % prefill at 3.6K, so go at >= +40 %;
- r5 opus-3 #1's split timeline;
- idea 4's profile.

If `-ub 4096` gives only ~+15 %, the upload model is wrong and this item is dropped.

**Tests.**
- CPU, new `tests/test-attn-chunk.cpp`: random Q/K/V, a single-sequence cache of n_past + S cells, the qwen4exp QSA chain and
  plain attention. Chunked must be bitwise equal to separate C-row ubatches on CPU. On SYCL0/SYCL1, bitwise is expected for
  the same shapes; otherwise |diff| <= 1e-3 is allowed and noted.
- Model level: logits on a 16K natural-text prompt (idea 4's filler), (ub 1024, chunk 0) vs (ub 4096, chunk 1024): G2 inside
  the Flash-Next A/A floor.

**GPU check.** One Flash-Next job, <= 60 min, C1 prewarmed:
- prefill ABAB at 16K and 63K (A frozen, B S = 4096 + chunk 1024);
- one fit128k at the planned S: GPU1 peak, no "failed to allocate";
- decode @4K, which is the unchanged path because decode rows are below C;
- G2 + smoke; needle 3/3 @64K.

**Ship.**
- prefill >= +30 % @63K and >= +20 % @16K, in both pairs;
- 128K completes with GPU1 peak <= today's;
- decode within +-1 %;
- G2 inside the A/A floor, smoke >= 8.

---

## 2. Draft context ubatch: set the existing `--spec-draft-n-ubatch` from the planner (VRAM, flags only)

**What exists [C].**
- `--spec-draft-n-ubatch` (common/arg.cpp:4224-4233, env `LLAMA_ARG_SPEC_DRAFT_N_UBATCH`) reaches the MTP context through
  `common_base_params_to_speculative` (common/speculative.cpp:2795-2797).
- No launch path sets it: no hit in `rust/ae-plan`, `ae/`, `tools/`, `rules.json` or `state/live/frozen.json`. So the 1-layer
  draft context runs at the target's ub 1,024.
- The batch allocator copies `embd_state` / `embd_state_row` per token when it splits a batch (llama-batch.cpp:930-975), so a
  1,024-token catch-up can run as several draft ubatches.

**Evidence [M].** Flash-Next at `-c 135168 -ub 1024` (state/topkmask/ab, sched_reserve lines):

| context | SYCL1 compute buffer, fallback mask | SYCL1 compute buffer, fused top-k mask |
|---|---|---|
| main (48 layers) | 940.31 MiB | 648.25 MiB |
| **MTP draft (1 layer)** | **1,340.73 MiB** | **1,048.72 MiB** |

The draft context reserves more than the whole main model's buffer on the card that has 1.0 GiB headroom at 128K (fit128k:
GPU1 peak 15.0 of 16 GiB). The live window runs at `-c 65536` with "128K not run (unstable)".

**Gain [E].** Most of the draft's buffer scales with ub x n_kv: selection mask 264 MiB, indexer score 132 MiB and pool mask
66 MiB at ub 1,024.
- ub 256: about **0.6-0.8 GiB less on GPU1** at 128K.
- ub 512: about 0.35-0.5 GiB less.

That is room for idea 1's S, for the 128K live window, or for VRAM-hungry layouts.
- **Speed.** Prefill: 3 extra draft ubatches per 1,024 target tokens, ~5-15 ms (<= 0.3 %), plus new oneDNN (q, seq) keys for the
  draft (a one-time cost per process; r3 item 12). Decode: none, since draft steps are 1-3 rows.
- **Lossless.** The target verifies every token; draft numerics only move the acceptance rate.
- **27B.** Same flag. I found no log with its draft buffer size; the first load line answers it.

**Files (no engine change).**
- `rust/ae-plan/src/planner.rs` (`base_config`: emit `--spec-draft-n-ubatch` per model; count the smaller draft buffer in the
  VRAM fit), `ae/planner.py` (parity), `rules.json` (`draft_ubatch` per model);
- `tools/live_run.py` `build_run_argv` and `rust/ae-launch` take it from the plan.

**Tests.** Golden plan test (Flash-Next emits the value, 27B emits its own), parity suite, `live_run` argv test.

**GPU check: rides on a queued Flash-Next job.**
- Two extra load-only launches (512, 256): read the sched_reserve lines.
- At the best value, one C1 pair: prefill @3.6K and @63K, decode @4K, acceptance, G2.
- One fit128k for the GPU1 peak.

**Ship.**
- GPU1 peak at 128K >= 0.4 GiB lower;
- prefill within -1 % at 3.6K and 63K;
- decode within +-1 %, acceptance within +-0.02;
- G2 pass, smoke >= 8.

If r3 item 4(b) moves the draft to SYCL0, the saving moves to GPU0, where it is still room for idea 1.

**Risk.** Low. Check at `-lv 4` that the `h_nextn` device rows (`embeddings_nextn_dev`) survive the split: no "extracting the
h_nextn rows to host memory" warning (llama-context.cpp:2054), and identical acceptance on a 3-turn chat.

---

## 3. Build the attention and QSA pool masks on the GPU from per-row lengths (bit-identical)

**What the code does [C].**
- **27B.** The F16 KQ mask is built on the host for every ubatch (`llama_kv_cache::set_input_attn_mask`,
  llama-kv-cache.cpp:1922-1993). Row 0 is a full n_kv scan; every other row is a `std::copy` of row 0 plus fix-ups (:1793).
  At the end of a 128K prompt it is [135,168, 1,024] F16 = 264 MiB.
  - The main context and the MTP draft context each build one.
  - Each is uploaded to both cards: a replicated input under the meta backend [E].
  - The uploads are async from the host's side (pinned staging ring, ggml-sycl.cpp:928-948; r5 opus-1), but the bytes still
    take time on each card's in-order queue.
  - GPU1 is on PCIe 4.0 x4 (r3 item 4): ~40 ms per 264 MiB copy [E at ~6.5 GB/s]. GPU0: ~12 ms.
- **Flash-Next.** The QSA `pool_mask` [n_pool, n_tokens] F16 (qwen4exp.cpp:775) is one prefix of `nv` zeros per row
  (llama-memory-hybrid-idx.cpp:907-934).
  - 66 MiB per ubatch at 128K, built for the main and the draft contexts.
  - 264-528 MiB at idea 1's S.

**Change (S-M, C++ scope: a new small op).**
- **New op `ggml_prefix_mask(ctx, type, ne0, lens)`:** `dst[j, i] = j < lens[i] ? 0 : -inf`, with `lens` I32 [n_rows] (4 KiB per
  ubatch). Files:
  - `ggml/include/ggml.h`, `ggml/src/ggml.c`;
  - CPU `ggml-cpu/ops.cpp`;
  - SYCL: a kernel next to `fill.cpp`, plus the `ggml-sycl.cpp` supports_op and dispatch;
  - `tests/test-backend-ops.cpp`.
- **27B host side.** `src/llama-graph.cpp` `build_attn_inp_kq_mask` (:35) creates `lens` plus the op instead of the
  [n_kv, n_tokens] input when `cparams.dev_mask` is set. `llama_kv_cache::set_input_attn_mask` fills `lens[i] = n_past + i + 1`
  when the precondition holds:
  - one sequence whose cells 0..n_used-1 are in position order;
  - causal;
  - no SWA, ALiBi, 2-D positions or `kv_rows`.

  Otherwise it builds today's mask. `can_reuse_kq_mask` must compare the mode.
- **Flash-Next host side.** `qwen4exp.cpp` `build_inp_kpool` / `llama-memory-hybrid-idx.cpp` `set_input_kpool` fill
  `lens[i] = nv(i)` under the same single-sequence check (p0 = 0).
- Switch `LLAMA_DEV_MASK`, default 0.
- The meta backend cannot split a source-less arange (qwen4exp.cpp:931). This op has a source (`lens`): confirm at load that
  tensor split accepts it.

**Bit-identical:** the same 0 / -inf values in the same layout, so FA reads the same bytes.

**Step 0 (no new job).** Put back the commented-out "kq mask time" timer (llama-kv-cache.cpp:1967, :1991) behind
`LLAMA_MASK_TIMING=1`, plus the input bytes per ubatch, and ride on any queued 27B long-context job.
- Go if mask build + mask upload >= 2 % of the 128K ubatch.
- Go anyway if idea 1 starts: idea 1 needs this op.

**Gain [E].**
- 27B prefill: +1-3 % @128K (342 -> ~346-352), +0.3-1 % @32K, 0 @4K.
- Flash-Next: ~0.5-1 % on its own.
- The 27B's pinned host compute buffer shrinks by ~264 MiB at 128K.
- An earlier gap supports the range: in the 0533 profile, the per-ubatch time not covered by GPU ops grows by ~0.1 s from 4K to
  128K once the FLASH_ATTN_EXT growth is taken out.

**Tests.**
- test-backend-ops PREFIX_MASK, F16 and F32, SYCL0/SYCL1 vs CPU.
- Host unit test: for random single-sequence cell states, the op's output equals `set_input_attn_mask`'s bytes, bitwise. The
  precondition rejects every multi-sequence, gap, SWA and kv_rows case.
- 27B greedy 3 x 512 byte-identical at switch 0 vs 1.

**GPU check.** One 27B 128K prefill ABAB, <= 30 min (fit128k shape, idea 4's filler).

**Ship.** Byte-identical greedy, and prefill +1 % or better @128K in both pairs. Alternatively it ships as idea 1's stage 1 on
identity alone.

Noted while reading: SYCL `supports_op` returns true for DIAG_MASK_INF of any type (ggml-sycl.cpp:7847), but the kernel asserts
F32 (:3588-3589). An F16 node would abort instead of falling back. Nothing emits one today.

---

## 4. Long-context yardstick on natural text, plus a Flash-Next long-context per-op profile

**What the harness does [C, M].**
- `tools/fit128k.py` builds its 128K prompt from `synth_text`, which is random words (ae/bench.py:33-42), and asks for a summary.
  The 27B answered "a nonsensical string of random words" (`state/fit128k/result.json` text_head).
- ae-speed v1 ends its random filler with "Ignore the text above. Write a long, detailed story …" precisely because continuing
  random words broke drafting (ae/bench.py:296-298). fit128k does not do this.
- The claim sheet's 128K decode rows (27B 13.1, Flash-Next 10.1) and the Flash-Next acceptance of **0.80 @128K vs 0.60 @4K** come
  from that prompt. The 128K numbers are not ae-speed v1 comparable.
- No Flash-Next per-op profile exists beyond 4K. Every Flash-Next long-context share in the papers is an estimate, mine
  included: upload vs attention vs indexer/top-k.

**Change (S, harness only).**
- (a) `tools/fit128k.py` + `ae/bench.py`: a natural-text long filler. MIT-licensed markdown from the engine tree
  (`engine/llama/docs/**/*.md` and the READMEs) in a fixed order, cut to the token target. This is licence-clean and contains
  no user data.
  - Arm 1: the ae-speed v1 decode instruction.
  - Arm 2: today's summary prompt.
  - Record acceptance and the needle result.
- (b) One Flash-Next job with `GGML_SYCL_OP_PROFILE=1` at 16K / 63K / 128K: frozen config, natural filler, the same report shape
  as `prof-report.md`. Add r5 opus-3 #1's split-timeline line if it has landed (upload time per CPU layer).

**Gain.** None by itself. What it settles:
- the claim-sheet 128K decode numbers, replaced by numbers measured on natural text;
- the shares behind four gates:
  - idea 1 (upload share);
  - r1 opus-2 #4 (QSA tile skip, held on the attention share of 128K prefill);
  - r1 item 7 (sparse verify FA share in decode);
  - the indexer/top-k cost.

**Tests.** Unit test: the filler is deterministic and lands within 1 % of the token target; harness argv test.

**GPU.**
- One Flash-Next job, <= 60 min (128K prefill is ~13 min unprofiled, maybe ~20 min with per-op sync).
- One 27B 128K natural-text speed run, no profile (0533 exists), ~8 min.

**Ship.**
- `research/` report and new claim-sheet rows;
- ae-speed gets a `long` probe (v1.1) at 64K and 128K.

---

## Notes for running or held items (no new work)

- **r2 item 10 (windowed MTP attention, held behind r4 item 3).** When it starts, add one more step: skip the MTP catch-up before
  P - W in `common_speculative_impl_draft_mtp::process` (speculative.cpp ~1700-1800), because only the last W prompt tokens
  need draft KV. The head cost -3.8 % prefill in 014 (old config), so this recovers up to ~+3-4 % on long prompts.
  Draft only, lossless.
- **S1.5 / P2 draft-length re-sweep.** Add a 32K and a 128K natural-text arm (idea 4).
  - At 128K the 27B pass is 37 % attention (0533), so one more verify row costs relatively less there than at 4K.
  - A per-context n_max (server per-slot `n_draft_max`, C++) only follows if those arms differ.
- **opus-3 r5 #2 and r1 item 10 come before idea 1.** They shrink idea 1's upload share. Re-estimate idea 1 after they land; the
  gains do not add.

## Checked, not proposed

- **Indexer cache compaction.**
  - Rows hold raw | pooled keys for every cell (qwen4exp.cpp:829), but a pooled key lives only in 1 of 4 rep rows.
  - A separate [n_pool] pooled array saves 37.5 % of the indexer cache: ~148 MiB per card at 135K (396 MiB today).
  - Raw keys must stay, because a truncation re-pools the tail.
  - M effort for 148 MiB. Revisit only if GPU1 is still short after idea 2 and r3 item 4(b).
- **Tokeniser and template time for 128K prompts.** fit128k wall 394.2 s = prompt 381.9 s + decode 12.2 s, so the request
  overhead is under 0.1 s.
- **Draft logits in prefill.** The MTP catch-up adds its tokens with output = false (speculative.cpp:1760), and the draft's
  `n_outputs_max` is n_parallel (:2792). Nothing to cut.
- **h_nextn extraction per ubatch.** ~42 MB per 1,024 tokens on Flash-Next, a few ms.
- **Device mask for decode.** r5 opus-1 puts the per-decode mask fill at ~1 % of a 128K pass. Idea 3's op covers it under the
  same precondition, but I count no decode gain.
- **Fused dequant GEMM above 64 columns, GQA packing in oneDNN SDPA.** Already in r4's not-proposed list; nothing new.
- **KV quantisation or eviction:** owner rule.

## Order

1. **#2** first: flags only, no engine change, and it rides on a queued Flash-Next job. It frees the GPU1 room that #1 and the
   128K window need.
2. **#4** next: harness plus one job. It makes the 128K claims honest and decides #1's gate and two held items.
3. **#3**, step 0 first (the timer rides along), then the op, as a standalone 27B item or as #1's stage 1.
4. **#1** once r1 1(e), #4 or opus-3 #1 shows the upload at >= 50 % of a ubatch. Opus high, C++ scope (lead's OK). Worktree
   `autoengine-r5-moebatch`.
