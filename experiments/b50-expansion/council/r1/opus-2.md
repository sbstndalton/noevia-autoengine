# Council r1, member 2 (Opus): prefill, long context and KV cache

Written 2026-11-14 ~09:45Z. Read-only: code reading of `autoengine/engine/llama` (master working tree) plus the docs named in the brief.
No GPU, containers or evalq jobs. `council/r0/VERIFIED-PLAN.md` does not exist, so the baseline is INTEGRATION-PLAN.md §1/§11, BACKLOG-ENGINE.md,
ITERATIONS.md up to 08:50Z and the claim sheet in LIVE-TEST-RUNBOOK.md.
Tags: **[M]** measured (cited), **[C]** read in code (file:line), **[E]** my estimate. None of the five ideas is in ITERATIONS as tried or rejected.

Baseline numbers (claim sheet): 27B 25.1 t/s @4K, prefill 411, 128K 13.1 decode / 342 prefill. Flash-Next 18.5 @4K warm,
prefill 229, 128K 10.1 decode / 171 prefill.

## Step 0, shared by ideas 1-5: one per-op profile (about 15 GPU-min, through evalq)

The prefill profile (BACKLOG U3, "#30594 profile prefill") has never been run. Run the frozen configs with `GGML_SYCL_OP_PROFILE=1` at
4K, 32K and 128K for each model. Record ms per pass (decode) and ms per ubatch (prefill) for FLASH_ATTN_EXT, GATED_DELTA_NET,
the exchange scope (`ggml_sycl_xchg_prof_scope`, ggml-sycl.cpp:8375) and MUL_MAT/MUL_MAT_ID. Also run one 27B prefill with
`GGML_SYCL_B50LINK_NULL=1` (timing only, output invalid; ggml-sycl.cpp:8119). Each idea below has a go/no-go gate on these numbers,
so nothing gets built blind (plan §11: "no kernel ports before a profile says the kernel is the cost").

---

## 1. 27B long-context decode: read each KV head once per verify pass (padded-GQA tile packing)

**What the code does [C].** With f16 KV, decode and the 3-row MTP verify both take the TILE kernel. The reasons:
- `fattn.cpp:137` sends only ≥ 32 rows to oneDNN.
- DPAS covers only q4_0/q8_0 KV.
- `fattn.cpp:269-272` skips VEC when `gqa_opt_applies`.

The 27B has 24 Q / 4 KV heads, head dim 256 (WORK-SPLITS-SURVEY.md:20), so GQA is 6, and under `-sm tensor` each card has 12 Q / 2 KV.
`launch_fattn_tile_switch_ncols2` (fattn-tile.hpp:1196-1212) only takes ncols2 ∈ {8, 4, 2} when the ratio divides evenly, so GQA 6 gets
**ncols2 = 2**. For 3 rows, `switch_ncols1` (:1117-1126) then picks cols_per_block 4, so ncols1 = 2 and there are 2 row tiles.
Each KV head is therefore streamed by 3 head groups × 2 row tiles = **6 independent tiles** per verify pass, and 3 per 1-row draft step.
Only L2 reuse between concurrent workgroups saves any of that traffic.

**Evidence [M+E].** On the fit128k image the 27B pass is ~100 ms @4K (21.6 t/s, 2.16 tokens/pass at acceptance 0.58) and ~166 ms @128K
(13.1 t/s, acceptance 0.59). That is **~66 ms of length-dependent cost**. Unique KV bytes per card per pass at 128K:
- target: 16 layers × 2 KV heads × 128K × 256 × 2 B × (K+V) = 4.0 GiB;
- MTP layer, 2 draft steps: ~0.5 GiB;
- total ≈ 4.5 GiB, which is **~25 ms at ~190 GB/s**.

The measured cost is ~2.5x that, which fits 6 streams with partial L2 hits.

**Change.** Pad GQA up to ncols2 = 8 (6 live heads, 2 masked) and put all ≤ 4 verify rows in one block (cols_per_block 32, ncols1 = 4).
Each KV head is then streamed once per pass.
- `fattn-tile.hpp` `flash_attn_tile()` :724-732: derive `z_KV`, `zt_gqa` and `head0 = z_KV*gqa_ratio + zt_gqa*ncols2` instead of
  `group(0)*ncols2`. Zero the Q loads, and skip the output, sink and meta writes, for `c >= gqa_ratio` (:815-816, :977, :1007-1017).
- `launch_fattn_tile_switch_ncols2` :1196-1212: when `GGML_SYCL_FA_GQA_PAD=1` (default 0) and `gqa_ratio % 8 != 0 && gqa_ratio > 4`,
  launch ncols2 = 8. In `switch_ncols1`, choose cols_per_block 32 for ne1 ≤ 4.
- The common launcher already counts padded tiles (`ntiles_z_gqa = ceil(gqa/ncols2)`, fattn-common.hpp:1036), and the stream-k fixup
  already guards `zt_gqa*ncols2 + c >= gqa_ratio` (:700-721). Only the kernel body and `flash_attn_combine_results` (:786-803) need the
  padded mapping. Upstream CUDA fattn has the same structure (MIT).

**Expected gain [E].** Length-dependent cost 66 → ~30 ms/pass, so **128K decode 13.1 → ~16-17 t/s (+25-30 %)**. 32K: ~+7 %. 4K: ~+1 %
(no regression expected). The gain is relatively larger on the current IQ4NL image, because its 4K pass is shorter. The MTP draft steps
(1 row: 3 streams → 1) also gain.

**Effort / risk.** M (~150 lines plus tests, 1-2 days). Risk medium. Padded heads must never write output; ncols = 32 at D = 256 needs a
register check (config (256,256,32) exists, 256 threads). The reduction order can change via nbatch_fa / parallel_blocks, so expect
near-identical output, not bit-identical.

**Go gate (step 0).** The FLASH_ATTN_EXT effective bandwidth on unique bytes at 128K must be below ~120 GB/s. If it already runs near
190 GB/s, drop the idea.

**Test that proves it.**
1. `test-backend-ops -o FLASH_ATTN_EXT -b SYCL0`, with new cases hs = 256, nh = 2, nr2 = 6, kv {512, 4096, 32768}, nb {1, 2, 3, 4, 8},
   mask, f16 (today nr2 = 6 is only tested at nb 75/1024, test-backend-ops.cpp:12858-12866). Must be all OK at PAD = 0 and 1.
2. `test-backend-ops perf -o FLASH_ATTN_EXT` at kv 131072, nb 3: GB/s before and after.
3. 27B ABAB on the frozen config, PAD 0/1: tools/fit128k.py speed @128K, plus a 32K probe and ae-speed v1 @4K (≥ -1 %).
   Then G2 pass, smoke ≥ 9, needle 3/3 @128K, MTP acceptance unchanged ±0.02.
- **Keep:** ≥ +15 % @128K in both pairs.

---

## 2. Flash-Next long-context decode: sparse (QSA) attention for the verify rows, not only 1-row decode

**What the code does [C].**
- Flash-Next's QSA layers pass `n_sel` (= kpool·min(n_pool, top_k/kpool) + kpool − 1 ≈ 2.1K cells) as `n_kv_max`
  (qwen4exp.cpp build_attn_qsa → `ggml_flash_attn_ext_set_n_kv_max`, llama-graph.cpp:3290).
- The SYCL sparse gather that uses this hint (fattn-sparse.cpp) is **off by default** (`GGML_SYCL_SPARSE_FA=0`, ggml-sycl.cpp:170/523;
  frozen.json `flashnext.env = {}`).
- Even when it is on, it **bails out for any Q->ne[1] != 1** (fattn-sparse.cpp:141).
- With MTP n = 2, every target pass is a 3-row verify, so all 12 attention layers run dense FA over all n_kv cells with a −inf mask.
  At 128K that is 3 GiB of KV per pass, read through the same multi-tile pattern as idea 1.

WORK-SPLITS.md row 7 (1-row sparse FA, env only) was proposed but never run.

**Change (S-M, ~60 lines).**
- `sparse_fa_applicable` (:141): accept 1 ≤ ne1 ≤ `GGML_SYCL_SPARSE_FA_MAX_ROWS` (8). Use `n_kv_g = PAD(ne1*n_kv_max + margin)`, the
  worst-case union, so overflow is impossible by construction.
- `sparse_fa_compact_mask` (:29-56): keep a cell if it is finite in **any** of the ne1 rows (loop rows, stride `mask->nb[1]`).
- `sparse_fa_gather_mask` already copies every row (:96-116), so each row keeps its own −inf for cells that only another row selected.
  Per-row semantics are exact.
- Then make SPARSE_FA = 1 the planner default for Flash-Next (rules.json env). Only nodes with an `n_kv_max` hint are affected, which on
  this model means the QSA layers.

**Expected gain [E].** The union is ≤ 6.3K cells (~5 % of 128K) instead of 128K, so attention at 128K drops from roughly 15-45 ms/pass to
~2 ms (gather included). On a ~200-240 ms pass, **128K decode 10.1 → ~11-12.5 t/s (+8-20 %)**. At 64K (the live window's context): +4-10 %.
No effect below ~13K (`SPARSE_FA_MIN_RATIO`). Step 0's FA ms/pass at 128K replaces the range with a number.

**Free step 0b (env only, no build).** Run `GGML_SYCL_SPARSE_FA=1 GGML_SYCL_DEBUG_SPARSE_FA=1` on the frozen Flash-Next at 32K/64K. Only
the 1-row draft steps go sparse, but this checks that the existing gather is correct on this model and that finite counts stay below
n_kv_g (no "OVERFLOW" lines).

**Risk.** Low-medium. The math is the same softmax over the same set; only the summation order changes. Flash-Next is not bit-reproducible
run to run anyway (top-1 0.989 A/A, b50-lead 04:32Z), so gate against that floor. Open check: whether the MTP head's own attention also
carries an `n_kv_max` hint.

**Test.**
1. test-backend-ops FA with the existing `n_kv_max` parameter (test-backend-ops.cpp:8999) and new cases nb {1, 2, 3, 4}, kv {8192, 32768},
   n_kv_max {512, 2048}. The mask keeps ≤ n_kv_max cells per row, with the rows sharing ~70 % of picks. Compare SYCL with SPARSE_FA = 1
   against CPU.
2. Flash-Next ABAB, SPARSE_FA 0/1 (prewarmed, C1 protocol), at 32K and 64K, plus fit128k speed.
   Then needle @32K/@64K, G2 inside the A/A floor, smoke ≥ 8.
- **Keep:** ≥ +8 % @64K in both pairs, @4K unchanged.

---

## 3. 27B prefill: pipeline the large-message exchange (bit-identical); also fixes a prefill numerics asymmetry

**What the code does [C].** The frozen 27B has `SYCL_ENABLE_DEFAULT_CONTEXTS=0` and no B50LINK, so every allreduce goes through
`ggml_sycl_comm_exchange` (ggml-sycl.cpp:8214-8243). Each one runs strictly in series on one in-order queue per card:
1. D2H on both cards;
2. a host wait on both;
3. two serial host `std::memcpy`;
4. H2D on both.

A prefill ubatch (1024 × 5120 = 5.2M elements) takes the BF16 path (:8448-8499): 10.5 MB each way per card, ~130 times per ubatch
(2 per layer + MTP). GPU1 sits on PCIe 4.0 x4 (measured.md:3), about 7 GB/s.

**Estimate [E].** D2H 1.5 ms + host copies ~1.5-2 ms + H2D 1.5 ms ≈ 5 ms per allreduce, while both GPUs wait. That is ≈ 0.65 s of the
2.49 s ubatch (1024/411), about **25 % of 27B prefill**. b50-link's S2.1 relay explicitly leaves messages ≥ 1 MB on this legacy path
(plan S2.1), so nothing in flight covers prefill.

**Change (S-M, ~120 lines, C++ in one function; a Rust large-message mode in b50-link's relay is the alternative).**
For `nbytes ≥ GGML_SYCL_XCHG_CHUNK_MIN` (env, default off):
- split the message into C chunks (`GGML_SYCL_XCHG_CHUNKS`, 4);
- run D2H on the compute queue and H2D on a second in-order queue per device (`ctx.stream(dev, 1)`), so the two PCIe directions run
  full-duplex;
- in the host loop: wait for D2H(j) → memcpy chunk j (both directions; a 2-thread split is optional) → submit H2D(j);
- return the last H2D events with `fast = 1`. The decompress-add kernels already `depends_on` them (:8486-8497; the
  `ggml_sycl_comm_xchg` struct at :8076 was built for this).

The bytes are unchanged, so the result is **bit-identical**. Messages under 1 MB (all of decode) stay on today's path.

**Expected gain [E].** ~5 → ~2-2.5 ms per allreduce, so **27B prefill +12-18 % (411 → ~460-485)**. The 128K prompt drops from ~380 s to
~330 s, and the cold 3.6K TTFT from 8.5 s to ~7.4 s. Decode is unchanged.

**Go gate (step 0).** The `B50LINK_NULL=1` prefill must be ≥ +12 % over normal, and the exchange-scope ms per ≥ 1 MB call must be ≥ 3 ms.
If the null-exchange ceiling is small, the link is not the prefill cost: drop the idea.

**Risk.** Low-medium:
- the Level Zero event-leak workaround (the host-wait comment at :8380-8383, level-zero#556): keep the host waits on D2H and only drop
  the H2D drain;
- the second queue must not be recorded into a SYCL graph (graphs are off: 021);
- buffer reuse across chunks needs the in-order guarantees spelled out (the same invariant comment as :8233-8234).

**Numerics finding in the same function [C], not a speed item.** The BF16 path truncates (shift, no rounding: :8457-8463). It is also
asymmetric: card 0 ends with `a + trunc(b)` and card 1 with `trunc(a) + b`, so the two replicas of the residual stream differ during
prefill. Decode (< 32K elements) stays FP32, which is why the decode-based quality gate never saw this. The gate compared two configs
that both use this path, so its "bit-identical" result does not cover it. Free fix: round-to-nearest-even in the compress kernel. With
the pipeline in place, FP32 for prefill (`GGML_SYCL_AR_BF16_MIN` to move the threshold) costs about today's time, so we can buy exact
prefill instead of speed if KL shows any effect.

**Test.**
1. Unit: a SYCL comm test (or test-backend-ops under `-sm tensor`) gives byte-identical allreduce output with CHUNKS = 1 vs 4 for nelem
   {32K, 1M, 5.2M, 5.2M + 7}.
2. 27B ABAB prefill (ae-speed v1 pp plus fit128k pp), CHUNK on/off. Greedy 3×512 must be byte-identical on and off, smoke 9.
- **Keep:** ≥ +8 % pp in both pairs, decode within ±1 %.
3. For the numerics item: an 8K-prompt KL test of BF16-trunc vs BF16-RNE vs FP32 (tools/demo_quality.py rows).

---

## 4. Flash-Next long prefill: skip fully-masked KV tiles of the QSA mask

**What the code does [C].** Prefill (≥ 32 rows) goes to oneDNN SDPA (fattn.cpp:137) with the dense QSA selection mask, so attention costs
O(n_kv) per query even though each query keeps only ~2.1K cells. The only existing skip is `flash_attn_mask_to_KV_max`
(fattn-common.hpp:1041), which finds the last live tile (the causal end), not the holes. QSA selects whole pools of kpool contiguous cells
(qwen4exp.cpp:64), so live cells cluster into a small set of KV tiles for a 64-row query tile.

**Evidence [M].** Prefill falls from 229 short to 171 @128K. About 25 % of the 128K prefill time is length-dependent, and dense attention
is the main length-dependent op.

**Change (M-L).**
- Add `flash_attn_mask_to_tile_list` next to `flash_attn_mask_to_KV_max`: a per (query tile, 256-cell KV tile) "any finite" list.
- In the TILE kernel's KV loop (fattn-tile.hpp `flash_attn_tile` main loop, :864-890), iterate only the listed tiles.
- Use this path for nodes with `n_kv_max > 0`, n_kv ≥ 16K and a scanned live fraction ≤ ~25 %; otherwise oneDNN.

Lossless by construction: a skipped tile is all −inf and contributes exactly 0.

**Expected gain [E].** Proportional to the live fraction. At ~10-25 % live, **Flash-Next 128K prefill 171 → ~200-215 (+15-25 %)**, 64K
+8-12 %, 0 below 16K. The main uncertainty is TILE vs oneDNN XMX speed per live tile: if TILE is ≥ 4x slower per tile, the win vanishes
above ~25 % live. Hence a microbench gate first.

**Risk.** Medium. It is a new dispatch rule on a hot path, and the scan cost at 128K × 1024 rows is ~0.3 GB of mask reads per layer per
ubatch (must stay < 5 % of the saving).

**Test.**
1. test-backend-ops FA, nb {64, 512}, kv {16K, 64K}, block-structured sparse mask with `n_kv_max`, SYCL vs CPU. Perf mode against oneDNN
   at the same shapes: go only if tile-skip ≥ 1.3x at 64K.
2. Flash-Next fit128k prefill A/B (prewarmed), needle @64K, G2 inside the A/A floor.

---

## 5. Chunked Gated DeltaNet kernel for prefill (both models), profile-gated

**What the code does [C].** `gated_delta_net_sycl` walks the prompt token by token (gated_delta_net.cpp:67) with two sub-group reductions
and dependent loads per step. The launcher says `//TODO: Add chunked kernel for even faster pre-fill` (:193). It runs in 48 layers of the
27B (64 − 16 full attention) and 36 of Flash-Next (48 − 12).

**Estimate [E].** The steps are latency-bound, at ~1-3 ms per layer per 1024-token ubatch, so the 27B spends 50-150 ms of a 2.49 s ubatch
here (**2-6 %**). The share on Flash-Next is smaller (expert uploads dominate). This is the smallest item. It is listed because the TODO
is explicit and it is the last serial-in-tokens op in prefill.

**Change (L).**
- A chunked WY-form kernel (chunk 64, fp32 accumulate) for n_tokens ≥ 64.
- The MTP verify path (n_tokens ≤ 4 with snapshot slots, `keep_rs_t`) stays on the recurrent kernel.
- Algorithm source: flash-linear-attention `chunk_gated_delta_rule` (MIT); vllm-xpu-kernels GDN (Apache-2.0) as a SYCL reference if it
  has one. Not XeStrata `gdn_tc` (LGPL).

**Go gate (step 0).** GATED_DELTA_NET must be ≥ 8 % of 27B prefill time. Otherwise drop the idea (plan §11 rule).

**Risk.** Medium. The summation order changes, so it is not bit-identical; gate on G2/KL. The state hand-off at chunk ends must match the
recurrent kernel's snapshot layout.

**Test.**
1. test-backend-ops GATED_DELTA_NET, n_tokens {64, 512, 1024, 1027}, S_v 128, H {16, 24}: SYCL vs CPU (rel ≤ 1e-4), plus perf mode.
2. 27B pp ABAB, then greedy 3×512 against the recurrent-kernel arm (expect a tiny drift; G2 pass, smoke 9, needle @32K).

---

## Ranking (impact per effort, all lossless or within the existing gate)

1. **#3 prefill exchange pipeline.** Bit-identical, small, one function, and an existing switch (`B50LINK_NULL`) measures its ceiling in
   one run. It also brings a free numerics fix.
2. **#1 padded-GQA FA.** The biggest long-context decode lever on the 27B; it also helps 32K.
3. **#2 multi-row QSA sparse FA.** Small code. A free env-only check (0b) can run first.
4. **#4 QSA tile skip** for Flash-Next 128K prefill, only after the microbench gate.
5. **#5 chunked GDN**, only if step 0 shows ≥ 8 %.

## Checked and not proposed (so nobody re-derives them)

- **KV quantisation (q8_0/q4_0 KV, INT4 KV):** owner rule (offload before quantising, plan §11). It is also slower here: q8 KV cost the
  35B decode 27.4 → 18.05 at 128K [M, measured.md:126].
- **Larger `-ub` for the 27B:** 35B measured -ub 2048 ≈ 1024 (961 vs 968) [M]. The 27B's 128K VRAM headroom is 2.1 GiB. Flash-Next
  `-ub 4096` is already planned (li67, ITERATIONS 23:55Z).
- **oneDNN SDPA for prefill:** already the default for f16 prefill (fattn.cpp:137). research-2 §2 should take this into account.
- **`--cache-reuse`** (refused on hybrid), **`-nkvo`**, the SSD KV sidecar (S4.5, not needed), and slot save/restore and `--cache-ram`
  (done, S4.1).
- **H2O / SnapKV / StreamingLLM / Quest-class eviction:** lossy, plan §10/§11.
- **fattn-dpas multi-row KV re-read (plan §10 intel 5):** DPAS runs only with q4_0/q8_0 KV. Our f16 KV takes TILE, and idea 1 is the
  concrete answer for it. The FA tile re-sweep (#31968, S2.5) is complementary: re-sweep after idea 1.

All GPU work above goes through evalq/C1 as usual (live test cancelled per li84, inbox 09:42Z: GPUs free, evalq only). I ran none of it (read-only brief).
