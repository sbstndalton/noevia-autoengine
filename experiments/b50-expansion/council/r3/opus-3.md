# Council r3, member 3 (Opus): MoE / Flash-Next (CPU experts, RAM cache, expert placement, prefetch, determinism)

Read-only round. I ran nothing on the GPUs, started no containers and queued no jobs. Sources I read:
- the code on autoengine master 7715483 (`engine/llama`);
- the VTune task table of b50-opus-s0 job 0504 (`agents/b50-opus-s0-files/profile/flashnext-default.tasks.csv`, llama-bench decode, head off, ncm 42, `-ts 26/22`);
- the expert byte table `state/ssd/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-061599/experts.tsv`, which is header data. I derived each tensor's quant type from bytes per weight: 2.25 bpw = Q2_0, 2.5625 = IQ2_S, 2.3125 = IQ2_XS, 2.0625 = IQ2_XXS.
- ITERATIONS.md 0522, 048b and fit128k; council r1 and r2 VERIFIED-PLAN; BACKLOG-ENGINE.

Labels: [C] code or header read, [M] measured in an existing log, [D] arithmetic from [C]/[M], [E] my estimate.

Not repeated here (already planned, staffed, measured or rejected):
- r1 items 1-14, including the offload cutoff, threads, `-ub 4096`, the dynamic CPU MMID split (item 8), pinned and overlapped upload (item 10) and the determinism bisect (item 14);
- r2 items 1-15, including alias-merge, hygiene, topkmask, shared-expert hoist, moe-reduce and PLE cool;
- S0.3/S0.4 locking and S1.1-S1.8;
- next-layer and history prefetch (< 1 %), the R4/IQK CPU kernels and `-ot` placement by per-type cost (S1.4).

The PLE table is already `TENSOR_READ_LAZY` (qwen4exp.cpp:217), so it gets `POSIX_MADV_RANDOM` (llama-mmap.cpp:756). There is no readahead lever left there.

## The finding behind items 1-3

Moving experts to the GPU has never paid off on Flash-Next decode. The hot pin (045d/e) gave short 18.0 -> 17.9. ncm34 (0522) gave equal short decode. The other session filed both as "no gain"; the code explains why:

- **No Q2_0 in the GPU grouped MoE GEMM [C].** `fg_visit_type` (fused-gemm.cpp:1066-1082) and `ggml_sycl_xmx_gather_type_enabled` (fused-gemm.hpp:88-107) list 15 types, and Q2_0 is not one of them. So a MUL_MAT_ID with Q2_0 weights and more than one token can use neither the device schedule (ggml-sycl.cpp:5926) nor the host grouped GEMM (:6087). It falls to the per-expert loop:
  - a D2H copy of the ids, then **`stream->wait()`** (:5956-5963);
  - a host counting sort;
  - one `ggml_sycl_mul_mat` per active expert (:6105-6130).
  - Q2_0 has no MMQ kernel (not in mmq.cpp), so a per-expert batch above 8 rows is dequantised to f16 (convert.cpp:667) and runs a oneDNN/oneMKL GEMM.
- **Q2_0 is the `ffn_down_exps` type of 30 of 48 layers [C, header]:** 1, 3, 5-27, 33, 36, 40, 41, 45. The other 18 are IQ4_NL. Gate and up are IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S or IQ3_XXS.
- **Single-token decode is fine.** The fused MMVQ path covers Q2_0 (mmvq.cpp:2850). But it requires `ne12 == 1` and `ids->ne[1] == 1` (ggml-sycl.cpp:5760-5768), so every 3-token MTP verify pass, every draft catch-up batch and every prefill ubatch leaves it.

What this costs today:
- **Prefill:** with op offload (batch >= 32), all 29 Q2_0 CPU-layer downs run this per-expert loop on the GPU, once per ubatch.
- **Verify:** each Q2_0 layer that is resident on the GPU adds one host wait plus about 25 tiny matmuls per pass. Today that is layer 45; ncm34 adds 36, 40 and 41; a hot pin adds up to 25 layers.
- **Determinism:** the per-expert GEMMs are exactly the "oneDNN picked by batch size" source that b50-prefetch's E1 lead suspects.

---

## 1. Q2_0 in the grouped/device MoE GEMM (switch `GGML_SYCL_MMID_Q2_0`, default 0)

**Change**
- `ggml/src/ggml-sycl/fused-gemm.cpp`:
  - `fg_visit_type` gets `case GGML_TYPE_Q2_0: return fg_visit_layout<block_q2_0>(reordered, f);`;
  - add the block dequant traits for `block_q2_0`: QK2_0 = 64, 18 bytes, value `(q - 1) * d`, the same as `ggml_vec_dot_q2_0_q8_0` in ggml-cpu/arch/x86/quants.c:711;
  - plain layout only (`fg_soa<block_q2_0>::supported = false`);
  - `fg_esimd_remap` keeps Q2_0 on the non-ESIMD combo, the caa0608 pattern.
- `fused-gemm.hpp` `ggml_sycl_xmx_gather_type_enabled`: `case GGML_TYPE_Q2_0: return g_ggml_sycl_mmid_q2_0 && (mask & GGML_SYCL_XMX_GATHER_Q2_0)`. Add a new bit in common.hpp:94ff. The env check keeps the default off, because the default mask is `~0`.
- `ggml-sycl.cpp`: read the env next to `GGML_SYCL_MMID_SCHED` (:489).
- Under `GGML_SYCL_MMID_STATS=1` (log only), count MMID calls per path (mmvq / device / host-grouped / per-expert) and print the count per graph compute. `ggml_sycl_mul_mat_id_needs_sync` (:7088) follows automatically.

**Expected**
- **Prefill [E].** A 1024-token ubatch routes 10,240 slots over 512 experts, so nearly every expert is active (about 20 rows each).
  - Today: about 29 layers x ~500 dequant + GEMM calls, plus 29 host waits. At 40-60 us per call that is 0.6-0.9 s per ubatch.
  - With the grouped GEMM: each Q2_0 down reads 512 x 0.46 MB = 236 MB once, about 2-3 ms per layer.
  - Against the measured 229 t/s (4.47 s per 1024 tokens, 048b), that is **prefill +13-22 %**. Short prompts of 32-200 tokens gain TTFT the same way.
- **Decode at ncm42:** only layer 45, so +0.4-0.7 % [E].
- **The real decode value is that it unblocks items 3c and 4:** GPU-resident experts stop paying a host round-trip on every verify pass.
- **Determinism:** about 14,500 oneDNN GEMM calls per prefill ubatch go away from the MoE.

**Effort** M (~150 lines C++, a port-style template add, C++ scope behind a switch). **Risk** low to medium: a wrong scale or offset is caught by the op test; prefill numerics change (f16 dequant GEMM -> XMX grouped GEMM), so use the A/A-floor gate, not byte-identity.

**Test**
- (0) **Step 0, no new kernel**: build with the stats line only and run one 4K prefill on the frozen config. Expected: about 29 per-expert-path MMIDs per ubatch. If the count is 0, my reading is wrong: stop and report.
- (1) test-backend-ops `-o MUL_MAT_ID`: add cases `type_a q2_0, n_mats 512, n_used 10, m 2560, k 640, n {3, 32, 1024}`, including -1 ids (hot-pin pass). Run on SYCL0 and SYCL1 at switch 0 and 1: all OK.
- (2) `test-backend-ops perf -o MUL_MAT_ID` with the same cases: switch 1 at most 0.2x of switch 0 at n = 1024.
- (3) Flash-Next C1 ABAB, switch 0 vs 1: pp @4K and @16K, decode short and @4K; G2 + smoke.
- (4) Report only: two fresh launches at switch 1 on the 37-47-token set and on a 4K prompt. Are the greedy texts identical now? This feeds r1 item 14.

**Ship:** prefill >= +8 % in both pairs, decode within +-2 %, quality inside the A/A floor (top-1 0.989, KL 0.0008), smoke >= 8.

## 2. Small-batch fused MMVQ for MUL_MAT_ID (2-4 tokens) (switch `GGML_SYCL_MMID_MMVQ_MAX_TOKENS`, default 1)

**Evidence [C]**
- Verify passes (3 tokens) and draft catch-up batches leave the MMVQ path because of the `ne12 == 1` check (ggml-sycl.cpp:5760).
- Supported types take the device schedule instead: one sort work-group builds a tile table (fused-gemm.cpp:1252ff), then a BN-wide XMX GEMM where an expert has 1-3 valid rows, then a zeroing kernel (ggml-sycl.cpp:5937-5952). Activations are f16 (`GGML_SYCL_DYNAMIC_PRECISION_F16` default, common.hpp:122).
- Single-token decode uses q8_1 activations. So **a token gets different MoE numerics when it is verified than when it is decoded alone**. That breaks MTP-on/off identity on Flash-Next; the 27B has that identity.

**Change**
- `mmvq.cpp` `mul_mat_vec_q_moe` (:2682) and `mul_mat_vec_q_moe_reorder` (:2943): one more grid dimension for the token. Offset ids by `t*ids_nb1`, the q8_1 src1 by `t*ne11` rows and dst by `t*nb2`.
- `ggml-sycl.cpp` `ggml_sycl_mul_mat_id_mmvq_eligible` (:5754): accept `ne12 <= max_tokens` with `ids->ne[1] == ne12`, and quantise all `ne11*ne12` rows in `ggml_sycl_mul_mat_id_mmvq_fused` (:5781).
- This covers every type in the MoE switch (mmvq.cpp:2825-2930), including Q2_0.

**Expected [E]**
- One kernel plus the quantise per MMID instead of schedule + GEMM + zeroing.
- At ncm42: about 20 MMIDs per pass (6 GPU layers plus the draft layer) x 20-60 us saved = 0.4-1.2 ms per pass, **+0.4-1 %**. With item 3c it scales to 42 layers.
- **Determinism:** the GPU MoE becomes batch-invariant, with the verify row equal to the decode row. On the CPU side, verify rows already take per-row `vec_dot`, because `ggml_tiled_min_batch` keeps the tiled path off at 3 rows (tiled.cpp:1241).
- Together with bf16nc, this makes **Flash-Next greedy MTP-on vs MTP-off byte-identity testable**. That would let later Flash-Next items use byte-identical gates instead of the A/A floor: fewer GPU runs per item.
- The unknown: MMVQ re-reads an expert once per token, but consecutive tokens share few experts (previous-token recall 0.41 at M = 16, EXPERT-PREDICTOR.md), so the bytes are about equal. The microbenchmark decides.

**Effort** S-M (~80 lines). **Risk** low: the 1-token path is unchanged and the switch is default 1.

**Test**
- test-backend-ops MUL_MAT_ID n = 2, 3, 4 for the six Flash-Next types (`m 640 k 2560` and `m 2560 k 640`, n_mats 512, n_used 10, with -1 ids): all OK.
- A new bitwise check: output row t of an n = 3 call equals the n = 1 call on row t.
- Perf at n = 3 against the device path. Go only if <= 0.8x the time.
- GPU check: C1 ABAB @4K head on. Plus one report run: Flash-Next greedy 256 tokens on the 37-47-token set, MTP on vs off, with bf16nc on. Report whether the text is identical.

**Ship:** >= +1 % @4K in both pairs or the identity result, quality inside the A/A floor. If it is below 1 % alone, it ships in item 3c's ABAB.

## 3. Put every CPU-expert layer on GPU0 (`-ts` only, ncm 42 unchanged); then use GPU0's idle VRAM for experts

**Evidence**
- [M] VRAM in use on the frozen config is 3.74 / 11.95 GiB @4K (048b) and 5.3 / 15.0 GiB @128K (fit128k): **GPU0 has ~10 GiB idle, while GPU1 has 1.0 GiB of headroom at 128K**.
- [M] GPU0 is PCIe 5.0 x8 (26.6 GB/s); GPU1 is PCIe 4.0 x4 (6.8 GB/s) (measured.md:124).
- [D] `-ts 26,22` puts layers 26-47 on GPU1, which includes the **16 CPU-expert layers 26-41**. Their prefill op-offload expert uploads (`llama_context::sched_copy_experts`, llama-context.cpp:3812) cross the x4 link. At 1024 tokens almost all experts are used, about 0.81 GiB per layer, so **13 GiB per ubatch crosses x4: ~1.9 s of the 4.47 s per 1024 tokens**.
- [M] 0522 (ncm34 `-ts 41,8`) gave prefill +15 % in both pairs. That run changed two things at once: 8 fewer CPU layers, and all CPU layers on GPU0. This item isolates the second.

**Change (stages a and b are zero code)**
- (a) Flash-Next candidate `-ts` such that the load log assigns layers 0-41 to SYCL0 (about `-ts 42,7`; check the log, layer split counts the output layer). Keep `--n-cpu-moe 42`, MTP n = 2 and 50g. GPU1 keeps the expert layers 42-47, attention 42-47, the output and the draft.
- (b) The same at `-c 135168` with `tools/fit128k.py`. Attention layers 27, 31, 35 and 39 move to GPU0 with their KV (~2 KiB per token per layer, ~0.27 GiB each at 135K) and attention weights. So GPU1 should gain about 2-3 GiB of headroom at 128K. That headroom is what r2 item 7 and r1 1(e) need for `-ub 4096`.
- (c) Only after items 1 and 2 merge: re-run the P10 hot-pin pair on this layout with `AE_HOT_EXPERTS_DEVICE=layer`. Every CPU layer's device is now GPU0, so the pin lands in the 9-10 GiB that sits idle today (~5,500 experts at 1.67 MiB, ~26 % of CPU-expert bytes, about 60-65 % of routes by the 0300 skew). Compare with 045d/e.

**Expected**
- (a) **Prefill +15-40 % [E]**: the upload of the 16 moved layers drops from ~1.9 s to 0.5-1.3 s per ubatch. The low end assumes ~10 GB/s pageable copies, the high end the full x8 link. If r1 item 10 makes uploads pinned, the gap gets bigger, not smaller.
  - Decode: neutral, +-1 %. Each layer has the same small hand-off; it just goes over the other link.
- (b) GPU1 128K headroom 1.0 -> ~3 GiB [D].
- (c) If the Q2_0/host-wait reading is right, hot-pin decode **+10-25 % [E, wide]**: the CPU does 35-40 % of today's routes, against serial GPU work of ~0.3-0.5 ms per layer. If (c) still shows nothing, my reading is wrong, and S1.6 (hot/cold overlap) is the remaining lever.

**Effort**: (a) and (b) none, one evalq job; (c) none, an existing feature. **Risk**: low. GPU0 compute buffer is per layer, not a sum, and GPU0 has 10 GiB free. Quality: the same weights and the same ops, so the A/A floor applies, plus smoke >= 8.

**Test**
- Load log: layers 0-41 on SYCL0.
- C1 ABAB: pp @4K and @16K, decode short and @4K.
- fit128k: GPU1 peak.
- (c): ABAB pin off vs on, plus `GGML_SYCL_MMID_STATS` showing 0 per-expert-path calls.

**Ship**
- (a): prefill >= +8 % in both pairs and decode within +-2 % -> new Flash-Next measured_best layout; frozen.json is left to the lead.
- (b): fit128k completes with GPU1 headroom >= 2 GiB.
- (c): >= +5 % @4K in both pairs.

## 4. MoE GEMV reorder for IQ4_NL on the GPU, plus the unmeasured P9 switch (switch `GGML_SYCL_MOE_IQ4NL_REORDER`, default 0)

**Evidence**
- [M, VTune 0504] The non-reordered MoE GEMVs run far below the B50's ~224 GB/s:

  | type | time per call | bytes | rate |
  |---|---|---|---|
  | IQ4_NL down | 230 us | 10 x 0.92 MB | ~40 GB/s |
  | IQ3_XXS | 140 us | ~6.3 MB | ~45 GB/s |
  | IQ2_S | 84 us | ~5.2 MB | ~62 GB/s |

- [M] The same gap on Q4_0 was closed by the MoE reorder: 008b went 34.9 -> 47.2 t/s.
- [C] `ggml_sycl_mul_mat_vec_q_id_reorder_supports_type` (mmvq.cpp:2790) covers IQ3_S, IQ3_XXS and Q4_0 but not IQ4_NL. The `iq4reorder` branch (caa0608) adds the IQ4_NL reorder for dense MMVQ only.
- [C] 18 layers have IQ4_NL down; 5 of them (42, 43, 44, 46, 47) are GPU-resident today, and the 13 CPU ones (0, 2, 4, 28-32, 34, 35, 37-39) count once item 3c pins them.
- [M/backlog P9] `GGML_SYCL_MOE_IQ_REORDER` (IQ3_S and IQ3_XXS MoE) is built but has never been measured.

**Change**
- Branch off `iq4reorder`. In `mmvq.cpp`, add `GGML_TYPE_IQ4_NL` to the MoE reorder support list and switch (:3060ff) with `reorder_vec_dot_q_sycl<GGML_TYPE_IQ4_NL>` from iq4reorder.
- In `opt_for_reorder_id`, reorder per expert (SoA) for IQ4_NL when the switch is on.
- **The caa0608 lesson:** once a MoE IQ4_NL tensor is reordered, the prefill grouped GEMM must read that layout (`fg_soa<block_iq4_nl>`, fused-gemm.cpp) or skip it. The tests below check this order.

**Expected [D/E]**
- GPU-resident expert GEMV at ncm42 is about 6 layers x ~0.5 ms ≈ 3 ms per token. Doubling the rate on the IQ4_NL down plus P9's IQ3 saves ~1-1.5 ms per token: **+1-2 % head off**, about the same head on through item 2's path.
- It scales with item 3c. With 42 pinned layers it is worth ~3x more.

**Effort** S (on iq4reorder). **Risk** low to medium: the shared reorder state between decode and prefill (the caa0608 class).

**Test**
- test-backend-ops MUL_MAT_ID iq4_nl, iq3_xxs and iq3_s on SYCL0 and SYCL1, switch 0 and 1. Run n = 1 first (installs the reorder), then n = 3 and n = 1024 on the same tensor: all OK.
- Perf at n = 1: <= 0.6x.
- GPU check: one Flash-Next C1 ABAB with four arms (P9 off/on x IQ4NL reorder off/on), head off and on.

**Ship:** >= +1.5 % @4K in both pairs; otherwise it rides in item 3c's ABAB. Quality inside the A/A floor.

---

## Notes for other owners (no new items)

- **r1 item 14 / b50-prefetch E1 (determinism):** Flash-Next MoE kernel selection depends on batch size in three ways:
  - 1 token -> MMVQ with q8_1 activations;
  - 2-64 tokens -> XMX grouped GEMM with f16 activations;
  - Q2_0 at any batch above 1 -> per-expert loop with a host wait, using oneDNN for more than 8 rows.

  Prefill always takes the last one for 29 layers. That fits "divergence follows prompt length". If E1 (`GGML_SYCL_ENABLE_DNN=0` A/A) comes back identical, item 1 is the fix for the MoE share.
- **0522's verdict "ncm34 is the prefill candidate":** try item 3a first. It may give the same prefill gain without moving 8 more layers' experts onto the GPU.
- **r1 item 10 (pinned upload):** size the microbenchmark per card. GPU1-side layers are bound by 6.8 GB/s whatever the staging, so item 3a should land first.
- **HOTX two-pass:** the hot pass and the cold pass run one after the other. After item 3c, S1.6 overlap is the next step, and its gain is bounded by the GPU hot-pass time that item 3c measures.

## Order I suggest

1. Item 3 (a)+(b): zero code, one evalq job, the largest prefill estimate. It is the layout for everything after it.
2. Item 1, step 0 first (stats line, one prefill); then the kernel. One Opus medium worker, worktree `autoengine-r3-mmidq2`.
3. Item 2 in the same worktree after item 1, since both touch `ggml_sycl_mul_mat_id`. Opus medium; microbenchmark gate.
4. Item 4 on iq4reorder: Opus medium, worktree `autoengine-r3-moeiq4ro`. P9 rides in its ABAB.
5. Item 3c after 1 and 2 merge: the hot-pin re-test that tells us whether expert placement on the GPU is worth anything on this box.
