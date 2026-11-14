# Council r2, member 2 (Opus): prefill, long context and KV cache

Written 2026-11-14 ~10:50Z. Read-only: code on the autoengine master working tree (`autoengine/engine/llama`), the r1
VERIFIED-PLAN, ITERATIONS/BACKLOG, the claim sheet, the 128K fit-probe logs (`autoengine/state/fit128k/server-*.log`, job 0513)
and the 27B per-op profile (`agents/b50-link-runs/s3-iq4nl/prof+nl/prof-1.tsv`, job 0511). No GPU, containers or evalq jobs.
Tags: **[M]** measured (cited), **[C]** read in code (file:line), **[E]** my estimate.

**Already taken, so not repeated here:** r1 items 5 (exchange pipeline), 6 (padded-GQA FA), 7 (multi-row sparse FA),
1(e) (`-ub 4096`), 10 (pinned expert upload), the held QSA tile skip and the rejected chunked DeltaNet. Also KV quantisation
(rule), `--cache-ram` and slot save/restore (done), `--cache-reuse` (refused on hybrid models) and D2 (shared system-prompt prefix).
I checked that none of the five ideas below is in ITERATIONS, BACKLOG, r1 or another worktree (grep over `agents/`, `council/`,
`autoengine/research`, the `autoengine-*` worktrees and `llama-upstream` @485af1f).

| # | Idea | Model | Gain (estimate unless tagged) | Effort | Output |
|---|---|---|---|---|---|
| 1 | SYCL kernel for the fused QSA top-k mask (today it falls back to ~24 ops) | Flash-Next | -0.28 GB VRAM @128K/ub1024 (-1.1 GB at ub 4096); +1.5-2.5 % decode; ~1 % prefill @128K | S-M | bit-identical |
| 2 | Context-aware ubatch: keep n_ubatch x n_kv constant | Flash-Next | lets `-ub 4096` (r1 1e) run at 64K-128K contexts without new VRAM | M | inside A/A floor |
| 3 | Hybrid-model checkpoints at the end of the reasoning block / tool-call boundaries during generation, plus a RAM budget | both | multi-turn TTFT: avoid re-prefilling 0.5-4K reasoning tokens (2-17 s) per turn, *if* stage 0 shows the loss | M | prefix-cache semantics (as today) |
| 4 | 27B prefill: implicit causal mask in the oneDNN SDPA, no host-built KQ mask | 27B | +1.5-5 % prefill @128K, 0 short | M | near-identical |
| 5 | Windowed attention for the MTP draft head only | both | +4-6 % decode @128K on the 27B, -0.25 GB VRAM per card; 0 @4K | M | identical (verify is exact); acceptance-gated |

---

## 1. Flash-Next: SYCL kernel for the fused QSA top-k mask

**What happens today [M+C].** Both 128K server logs for Flash-Next (`state/fit128k/server-flashnext.log`) say:
`resolve_fused_ops: layer 3 is assigned to device SYCL0 but fused top-k mask is assigned to device CPU (usually due to missing
support)` / `fused top-k mask not supported, set to disabled`. The same lines appear for layer 48 on SYCL1. The cause:
- `GGML_OP_TOP_K_MASK` has a CPU kernel (ggml-cpu/ops.cpp:11644) and a CUDA kernel (ggml-cuda/top-k-mask.cu, 141 lines, MIT).
  The SYCL backend has none: no case in `ggml_sycl_supports_op` (next to `GGML_OP_LIGHTNING_INDEXER`, ggml-sycl.cpp:7646) and
  none in the compute switch (:6307). Upstream SYCL @485af1f doesn't have one either.
- So `resolve_fused_ops` (llama-context.cpp:885-889) turns `cparams.fused_top_k_mask` off. `build_qsa_sel`
  (qwen4exp.cpp:808) then takes the fallback at :893-945 on every QSA layer (12 per pass):
  `get_rows, concat, fill, repeat_4d, fill, repeat_4d, get_rows, scale_bias, clamp, repeat_4d, cast, scale_bias, clamp, concat,
  fill, cumsum, scale_bias, cast, sub, mul, add, cast, set_rows, cont` (about 24 kernels). The fused path (:882-891) is
  `fill` (1-D) plus one `top_k_mask` kernel.
- The fallback also materialises the mask twice: `mask_all` = (n_kv + n_sel) x n_tokens f16 via `ggml_repeat_4d`, then
  `ggml_cont` of the view into a second n_kv x n_tokens tensor. Both are alive during the `cont`. The comment at :903 says it
  too: `TODO: figure out to reduce the large compute buffer that this creates`.

**Expected gain.**
- *VRAM [E from code].* Worst-case reserve at `-c 135168 -ub 1024`: (135168 + 2063) x 1024 x 2 B = 281 MB is saved on each card
  that holds QSA layers (both do: layers 3 and 48 are named). At `-ub 4096` (r1 1e) it is 1.1 GB, and at the live
  `-c 65536 -ub 4096` it is 537 MB. GPU1 has 1.0 GiB headroom @128K [M, 0513]. This is "up to": the saving counts only where
  the mask tensors set the graph's peak, which at long context they likely do. Read `llama_memory_breakdown` / the compute
  buffer line before and after.
- *Decode [M+E].* Small ops on these cards cost 6-13 us net per call (prof-1.tsv: SCALE 5.5-6.1, CPY 7.0, CONT rows3 6.5-7.4,
  SET_ROWS 13.2-13.5 us). 22 fewer kernels x 12 layers x ~7-10 us = **1.8-2.6 ms per target pass**. The Flash-Next pass is
  about 106 ms @4K (18.5 t/s at ~1.96 tokens per pass), so **+1.5-2.5 % @4K**, and about the same at 128K (the decode tensors
  have 3 rows, so it is launch-bound, not byte-bound).
- *Prefill @128K [E].* About 3 passes of 256 MB per layer go away (repeat write, cont read and write): ~9 GB per ubatch, about
  45-90 ms of a ~6 s ubatch (1024/171 t/s). That is ~1 %.

**Change (S-M, ~150 lines C++ port, no new logic).**
- New `ggml/src/ggml-sycl/top-k-mask.{cpp,hpp}`: port `top_k_mask_kernel` one-to-one. One work-group per dst row: fill the row
  with -inf (16-byte stores when aligned), barrier, then one work-item per pick or extra cell copies `mask_row[c]`. Keep the
  `score > -INF` liveness check and the `blocks`/`extra` bounds checks exactly as in the CUDA kernel. F16 and F32.
- `ggml-sycl.cpp`: add `case GGML_OP_TOP_K_MASK` in `ggml_sycl_supports_op` (types F16/F32 dst, I32 top_k/blocks/extra, F32
  score) and in the compute switch. Behind `GGML_SYCL_TOP_K_MASK` (default 0 per the C++ rule; when 0, supports_op returns
  false, so today's fallback runs).
- No llama-side change: with the op supported, the existing probe keeps `fused_top_k_mask` on.

**Risk.** Low. The mask values are exactly 0 or -inf and the picked set is defined by the same inputs, so the FA input is
identical byte for byte. The only trap is the duplicate-cell rule (the fallback maps dead slots to dump rows; the fused kernel
writes the same value twice, which is benign). The existing test cases cover padded pools, invisible picks and extra cells.

**Test that proves it.**
1. `test-backend-ops -o TOP_K_MASK -b SYCL0` and `-b SYCL1` with the switch at 1: the existing four cases
   (test-backend-ops.cpp:10644-10647: n_kv 256/1001/512, blocks, extra, invisible picks) must be OK for F16 and F32. Add one
   Flash-Next shape: n_kv 65536, kpool 48, n_top 42, extra 47, rows 3 and 1024.
2. Load log shows `fused top-k mask enabled` and no `assigned to device CPU` line. Compute-buffer line on SYCL1 at
   `-c 135168 -ub 1024`: expect about -270 MB.
3. Flash-Next C1 ABAB, switch 0 vs 1, @4K and 64K. Greedy 3 x 512 should be **byte-identical within one launch pair**. Flash-Next
   is not run-to-run deterministic, so compare logprobs against the A/A floor (top-1 0.989, KL 0.0008) and expect it to sit at
   the floor. Smoke >= 8.
- **Ship:** tbo all OK; @4K >= +1 % in both pairs or the VRAM saving confirmed with @4K within noise (the VRAM saving alone is
  worth shipping, because it unblocks item 2 and r1 1(e)/10 at long context).

---

## 2. Flash-Next: context-aware ubatch (keep n_ubatch x n_kv constant)

**Why [M+C].** Flash-Next prefill uploads the routed CPU-expert weights once per ubatch (op offload, ITERATIONS 23:55Z;
ggml-backend.cpp:1395-1400 sends every CPU-weight op to backend 0). So `-ub 4096` cuts a 4K prompt's uploads 4x. That is r1
item 1(e), the zero-code A/B. But the n_kv-sized compute tensors (QSA masks, the FA mask, the oneDNN mask input) scale with
n_ubatch x n_kv. At 128K they grow 4x, and GPU1 has 1.0 GiB headroom [M, 0513]. So 1(e) can only win by giving up long
context, or by reserving more VRAM (fewer GPU experts, which means slower decode).

**Change (M).** Reserve for two corners and pick the ubatch per decode:
- `src/llama-context.cpp` decode (:2826 `memory->init_batch(*balloc, cparams.n_ubatch, embd_all)`): pass
  `n_ubatch_eff = clamp(pow2_floor(B / n_kv_next), n_ubatch_min, n_ubatch)`, where `n_kv_next` = the sequence's current
  `seq_pos_max + 1` plus the batch, and `B = n_ubatch_min x n_ctx` (the budget today's reserve already pays for). Switch
  `LLAMA_UBATCH_KV_BUDGET` (default off). Planner flag via rules.json for Flash-Next only.
- `sched_reserve` (:1020-1077): when the switch is on, reserve at (n_ubatch_max, n_kv = B / n_ubatch_max) and at
  (n_ubatch_min, n_kv = n_ctx). gallocr keeps the max of both. This needs `init_full` with an n_kv cap in
  `llama_kv_cache` / `llama_memory_hybrid_idx` (llama-memory-hybrid-idx.cpp:73), a few lines.
- Result with B = 1024 x 131072: ub 4096 up to 32K, 2048 up to 64K, 1024 above. The n_ubatch-only tensors (FFN, MUL_MAT_ID
  intermediates, the uploaded expert rows) are reserved at 4096, which is exactly what 1(e) has to fit anyway.

**Expected gain.** Whatever 1(e) measures for short and mid prompts, now kept at 64K/128K-capable configs. If 1(e) gives
>= +15 % prefill, this keeps it for prompts <= 32K at today's 128K VRAM. With idea 1 in, the mask term is single, not double.
No gain at all if 1(e) fails, so **gate: 1(e) passes its +15 % rule**.

**Risk.** Low-medium. A ubatch-size change can change the GEMM kernel choice, so output is "inside the A/A floor", not
bit-identical. Also watch the MTP draft context: it processes the same ubatches (common/speculative.cpp process(), :1700 ff.),
so its `n_batch_tgt` assert (:1743) must see the effective size, not the configured one.

**Test.** Unit: the n_ubatch_eff function at n_kv {1K, 31K, 33K, 70K, 131K}. GPU: Flash-Next C1 ABAB (switch 0 at
`-ub 1024` vs switch 1 at max 4096): prefill at 4K, 16K and 32K prompts, plus fit128k. No allocation error, VRAM peak on GPU1
<= today's +100 MB, decode @4K within +-1 %, needle @64K, quality inside the floor.
- **Ship:** prefill >= +15 % at 4K-32K in both pairs, fit128k completes.

---

## 3. Hybrid models: checkpoints during generation (end of reasoning, tool-call start) and a checkpoint RAM budget

**What the code does [C].** Both models are hybrid (DeltaNet + attention). The recurrent state cannot be rolled back past
`n_rs_seq` tokens, so on a prefix mismatch the server must restore a context checkpoint taken *before* the mismatch, or
re-process the whole prompt (tools/server/server-context.cpp:4282-4335). Checkpoints are created **only during prompt
processing** (the single `create_checkpoint` call, :4639): at user-message starts that are >= `checkpoint_min_step` (8192)
past the last one, at the last user message, and at `n_ubatch + 4` and 4 tokens before the prompt end (:4555-4583). Nothing is
checkpointed while the answer is generated.

**Why it matters.** Turn t+1's prompt = turn t's prompt + the rendered assistant turn t + the new user turn. If the client
re-renders turn t differently from the generated tokens, the best checkpoint is 4 tokens before the end of turn t's prompt.
The server then re-prefills **all of turn t's generated tokens**. Two common ways for that to happen:
- reasoning is kept (the server logs `chat template supports preserving reasoning, it is enabled by default`), but the template
  normalises whitespace around `<think>`/`</think>`;
- tool calls are parsed to JSON and re-rendered by the template (argument order, quoting, spacing), so they differ from the raw
  tokens.

With 0.5-4K reasoning tokens that costs **1.2-10 s on the 27B (411 t/s) and 2.2-17 s on Flash-Next (229 t/s) of TTFT per
agent step** [E from the claim-sheet prefill rates]. If the divergence is after `</think>`, a checkpoint at `</think>` cuts
the redo to the tool-call or answer tokens (typically 50-300, so 0.1-1.3 s).

**Stage 0 (measure first, ~10 GPU-min, one evalq job per model).** This is the same harness as D2 (`tools/multislot.py`), but
for one chat. Replay a QA-named 5-turn agent transcript (reasoning on, 2 tool calls) with `--slots-debug`, and log per turn:
`n_past` vs the cached size, `restored context checkpoint ... n_tokens`, and `timings.prompt_n` vs the new tokens.
**Go only if** prompt_n exceeds the truly new tokens by >= 300 on >= 2 of the 5 turns. Also record the checkpoint
`size = X MiB` line. My estimate is ~150 MB per checkpoint on the 27B (48 DeltaNet layers x 48 v-heads x 128 x 128 x 4 B) and
~75 MB on Flash-Next. Checkpoints hold only the recurrent state (`PARTIAL_ONLY` skips full-attention KV,
llama-kv-cache.cpp:2239).

**Change (M).**
- `server-context.cpp`, generation loop (after the accept/rollback block at :5019-5040, where the state sits exactly at the
  accepted position): create a checkpoint when the token just accepted is `</think>`, the tool-call start token, or every
  `--ctx-checkpoint-gen-every N` generated tokens (default 0 = off). Reuse `create_checkpoint`, with pos_min/pos_max from the
  target memory and the draft's `data_spec`, the same as the prompt path. Switch `--ctx-checkpoints-gen` (default off).
- RAM budget: today's limit is `n_ctx_checkpoints` = 32 per slot (common.h:663). That allows ~4.8 GB on the 27B, or ~2.4 GB on
  Flash-Next, where every GB taken from the page cache costs expert hits (page-cache state swings decode up to 35 %,
  BACKLOG P8). Add `--ctx-checkpoints-mib` (evict oldest first, but never the newest prompt-end pair), and set it to
  ~600 MB for Flash-Next in rules.json.

**Risk.** Medium. The checkpoint must be taken after the verify rollback, never mid-draft, or a restore would carry drafted
tokens. Restoring a generation-time state is exact for the tokens it covers, but the following tokens are re-prefilled in a
different ubatch shape than the original decode. That is the same "prefix cache" semantics `--cache-ram` already has, not
bit-identical to a cold run.

**Test.** Unit (server test with the stub model): a forced mismatch right after `</think>` restores the generation checkpoint
and `prompt_n` equals the post-boundary tokens. A mismatch inside the reasoning falls back to the prompt-end checkpoint.
GPU: the stage-0 replay on/off; greedy text of turn 5 identical to the off run, smoke >= 9/8, RSS growth reported.
- **Ship:** median TTFT of turns 2-5 <= 0.5x off on at least one model, RSS within the new budget.

---

## 4. 27B long prefill: implicit causal mask in the oneDNN SDPA

**What the code does [C].** For every prefill ubatch the host fills an n_kv x n_tokens f16 KQ mask
(llama-kv-cache.cpp:1717-1880). That is one O(n_kv) row walk, then a 2*n_kv-byte memcpy per row with patching. The mask is
uploaded to both cards (mirrored input under `-sm tensor`) and read by `ggml_sycl_flash_attn_ext_onednn` as a
`[1,1,1,q,seq]` broadcast Add in the SDPA graph (fattn-onednn.cpp:184-187, bound at :388). For the 27B (one sequence, no SWA,
no ALiBi, no QSA) the mask carries no information beyond "cell j visible iff pos_j <= pos_i".

**Cost [E].** At 128K, end of prompt: 131072 x 1024 x 2 B = 268 MB per ubatch.
- Host fill: ~25-40 ms single-threaded.
- H2D to each card: ~38 ms at GPU1's PCIe 4.0 x4 [measured.md:3].
- Inside the SDPA: the mask rows are re-read per head unless L2 catches them. A 64-row q-tile of mask is ~16 MB, about the
  whole L2.

Averaged over a 128K prompt this is ~40-50 ms of idle host/link time per ~3 s ubatch (1.5 %), plus 0-4 % of SDPA mask reads.
**Total +1.5-5 % on 128K prefill (380 s -> ~362-375 s), ~0 below 16K.** It is lower priority than 1-3; it goes ahead only
if r1 item 2(a)'s 128K profile shows FLASH_ATTN_EXT + input upload >= 15 % of the 128K ubatch.

**Change (M).**
- `fattn-onednn.cpp` `build_sdpa` (:159): a second partition variant with an implicit causal mask. Replace the `mask_add`
  op with the oneDNN Graph GenIndex(row) + offset Add + GenIndex(col) + GreaterEqual + Select(-inf) pattern, which is
  oneDNN's documented implicit-causal SDPA form (Apache-2.0). Verify that the image's oneDNN version fuses it into the sdp
  kernel (the same `parts.size()==1 && is_supported()` check already at :208). Cache key gets a "causal" bit.
- `src/llama-graph.cpp` (the `llm_graph_input_attn_kv` set_input and the FA build): when the ubatch is a single sequence,
  n_tokens >= 32, causal, no SWA/ALiBi, and the KV cells [0, n_kv_used) hold positions in order, set an `ggml_flash_attn_ext`
  op-param flag "causal from pos0 = P" and skip the mask fill. The kv cache answers "cells dense and ordered" in O(1) if it
  tracks it, or with one O(n_kv) scan, which is still cheaper than the fill. Otherwise build the mask as today.
- `fattn.cpp:137` dispatch and `ggml_sycl_fattn_onednn_supported` (fattn-onednn.cpp:30-110): accept `mask == nullptr` when the
  flag is set. Every other backend and path must still get a mask, so the flag is honoured only where the SYCL oneDNN path
  will run (resolved per graph like the other fused-op probes). Switch `GGML_SYCL_FA_IMPLICIT_CAUSAL`, default 0.

**Risk.** Medium. The bottom-right alignment must match n_kv padding exactly (that is why the "dense and ordered" check
exists). The softmax over the same set in a different kernel order is near-identical, not bit-identical.

**Test.** test-backend-ops FLASH_ATTN_EXT with a causal mask vs the flag (hs 256, nh 12/2, q {32, 1024}, kv {1024, 33000,
131072}): max abs diff <= 1e-3 against CPU. 27B ABAB on fit128k pp and ae-speed pp; greedy 3 x 512 at 8K and 32K prompts
(byte-identical expected only for decode tokens after an identical prefill state, so gate on G2 + smoke 9). Needle 3/3 @128K.
- **Ship:** fit128k pp >= +3 % in both pairs, short pp within +-1 %.

---

## 5. Windowed attention for the MTP draft head only (lossless output)

**What the code does [C].** The MTP draft context keeps its own full-length KV for its single attention layer and attends to
all of it on every draft step (qwen35.cpp graph_mtp :482 ff., `build_attn_inp_kv()` :540; Flash-Next MTP likewise,
qwen4exp.cpp:577). It also re-processes every prompt ubatch through that layer (`process()`, common/speculative.cpp:1700 ff.).
Verification by the target is exact, so the draft head's attention span changes speed (acceptance), never output.

**Cost [M+E].** 27B @128K: unique KV per card per pass is ~4.0 GiB target plus ~0.5 GiB for the two 1-row draft steps
(r1 opus-2 #1). Of the ~66 ms length-dependent pass cost [M: 100 -> 166 ms], ~7 ms is draft attention, and those steps are
serial and single-row (3 TILE streams each, so the least efficient FA calls in the pass). The MTP KV itself is 0.5 GiB at
135K on the 27B (0.25 per card) and ~0.25 GiB on Flash-Next's MTP device (GPU1, 1.0 GiB headroom).

**Change (M).** Give the MTP context an SWA-style cache: `n_swa = W` (`LLAMA_MTP_WINDOW`, default 0 = off; try 8192/16384),
`swa_type = STANDARD`, cache size `W + n_ubatch` (the ring sizing `llama_kv_cache` already does for the SWA half of an iswa
cache).
- Files: the MTP-context memory creation (`llama_model::create_memory` path for `LLAMA_CONTEXT_TYPE_MTP`, and the cparams in
  llama-context.cpp:2139 ff.); nothing in the graph, because `set_input_attn_mask` already applies `is_masked_swa`
  (llama-kv-cache.cpp:1862-1866).
- The server already handles an SWA draft context: `ctx_dft_seq_rm_type` and the checkpoint path, server-context.cpp:1520,
  :4454-4456.

**Expected gain [E].** 27B decode @128K +4-6 % (13.1 -> ~13.7-13.9), @32K +1-1.5 %, @4K 0. It is larger after r1 item 6
lands (the target's share of the length cost shrinks). It also saves the 0.25 GiB/card of VRAM, and ~1/17 of the attention
work in 128K prefill.

**Risk.** Acceptance on long-range copying (quoting a passage from 50K tokens back, code edits against a file far up). Flash-
Next's acceptance *rises* to 0.80 @128K (from 0.60 @4K, claim sheet), which may mean its head copies from far context; a
window could cost exactly that. So the gate is on acceptance, per model, and the default may well end up "27B only" or
"off".

**Test.** Unit: SWA-ring MTP cache over 3 prefill ubatches + rollback of 2 drafted cells keeps `pos_max` consistent. GPU
(both models, W in {8K, 16K} vs off):
- fit128k speed;
- a 64K "copy paragraph k" prompt and a 64K code-edit prompt: acceptance within -0.02 of off;
- @4K acceptance unchanged;
- greedy 3 x 512 byte-identical vs off on the 27B (exact verify).
- **Ship:** >= +3 % @128K in both pairs with all acceptance gates met.

---

## Ranking and order

1. **#1 fused top-k mask:** smallest, bit-identical, verified by two log lines, and it frees GPU1 VRAM that items 2 and r1
   1(e)/10 need. Start now (C++ port, lead's OK per the C++ rule).
2. **#3 stage 0:** one cheap replay job decides whether the biggest TTFT item exists at all. Build it only on go.
3. **#2 context-aware ubatch:** start the moment r1 1(e) reports. It turns a short-prompt win into one that keeps 128K.
4. **#5 MTP window:** after r1 item 6 (they share the FA measurements, and the gain is clearer afterwards).
5. **#4 implicit causal:** only if r1 2(a)'s 128K profile clears its 15 % gate.

## Checked and not proposed

- **Pipeline parallelism for Flash-Next's layer split:** off because `--n-cpu-moe` counts as a tensor override
  (llama-context.cpp:691). Turning it on multiplies the offloaded expert input copies by n_copies, which does not fit 16 GB cards.
- **Lightning-indexer kernel** (scalar FP32, lightning-indexer.cpp): it is only ~2.8 MFLOP per token per layer at 128K
  (4 heads x 128, pool 48: WORK-SPLITS.md:13), ~1 % of a 128K ubatch. Not worth a kernel.
- **MTP output rows in prefill:** only the last row gets logits (`inp_out_ids`, qwen35.cpp:633). The h rows go to the draft
  context (on the 27B through host memory, because the meta device has no events: `h_nextn_dev_alloc` warning in
  server-27b.log). That is 20 MB per ubatch, negligible.
- **Removing the `wait_and_throw()` after each oneDNN SDPA on multi-GPU** (fattn-onednn.cpp:405): ~17 syncs per ubatch, next to
  the 130 allreduce host syncs, so <0.1 %.
- **Message-boundary prompt checkpoints:** upstream already does these (server-context.cpp:4555-4583). Idea 3 is the
  generation-side gap only.
