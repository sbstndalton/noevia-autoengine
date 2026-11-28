# Council r5, member 1 (Opus): decode kernels, GPU-to-GPU exchange, MTP draft path

Read-only. I read autoengine master 7b6fd873 (`engine/llama`). No GPU, no containers, no evalq jobs. The only thing I ran
is one CPU microbenchmark, on E-core 23 (outside the cores 0-15 that evalq's noise check watches), through `~/bin/devrun`:
`council/r5/opus-1-bench/topk_bench.cpp`, result in `result-ecore23.txt`.

## Where the 27B decode pass goes, and what is left

This is the frozen 27B config (tensor split, MTP n=2, IQ4 reorder): **87.2 ms per pass** and 2.24 tokens per pass
(0563 `off` arm: 87.17 / 87.61 ms). The weight traffic per card per pass is:

- target weights ~8.4 GB plus the output head read three times (verify, draft 1, draft 2; 0.52 GB per card each) plus the MTP
  layer twice, so **~9.7 GB per card**;
- the measured mat-vec rates per type (0511 profile, dev0, 3-row pass) are q5_K ~196 GB/s, q6_K ~186 GB/s and q4_K ~177 GB/s.
  iq4_xs was ~97 GB/s before the reorder and is about ~190 GB/s now (the reorder took ~9 ms off the pass). The output head
  runs at 203 GB/s (2.57 ms for 0.52 GB);
- so weight streaming is **~47-51 ms per card**, at about 85-90 % of the card's 224 GB/s. The most a better mat-vec kernel can
  still win there is about 4-5 ms.

That leaves **~36-40 ms per pass (40-45 %) that is not weight traffic**. The named parts are the exchange (~6.4 ms,
128-130 allreduces at ~50 us), FA @4K (~1.7 ms per card) and the tiny kernels that the per-op-synced profile puts at ~19 ms
per card. That profile overstates small ops: r2-mtpmerge showed it valued a whole MTP decode at 1.9-3.0 ms, and removing it
saved <= 0.3 ms. **Nobody has measured this remainder without per-op sync.** I checked the obvious host candidates:

- **Host sampling is ~1 %, not the gap.** The fill plus `std::partial_sort` path of `common_sampler::set_logits` and
  `llama_sampler_top_k_impl` (common/sampling.cpp:134-166, src/llama-sampler.cpp:194-206, :322-339) costs
  **230-234 us per row** at n_vocab 248,320 and k = 10/20/40 on an E-core. A P-core is probably ~150 us. A pass samples 5 rows
  (3 verify + 2 draft), so that is ~0.75-1.2 ms, or 0.9-1.3 % of a pass. A one-pass threshold top-k gives the same ids and
  logits (0 of 1,200 rows differ) at 134-142 us per row. That saves ~0.4 %, which is not worth a seat.
- **The 021b `-bs` row was a null test.** `llama_context::set_sampler` refuses every backend sampler under tensor split
  (src/llama-context.cpp:2209-2214, "backend sampling not supported with SPLIT_MODE_TENSOR; using CPU"; the line is in every
  27B server.log, e.g. agents/r2-mtpmerge-runs/p1-028c3ed/off/server.log). Both 021b arms sampled on the CPU, so its "+1 %"
  says nothing about GPU sampling. Together with the benchmark above, **r1 opus-1 #5 step 1 (device top-k under tensor split)
  is worth <= ~1.3 %, and I suggest closing it.**
- **Input uploads are already async.** `ggml_backend_sycl_buffer_set_tensor` goes through a pinned staging ring with no drain
  (ggml-sycl.cpp:928-948).
- **The host is not the bottleneck while the exchange is event-ordered.** The meta backend enqueues device 0's segment, then
  device 1's, then the allreduce, all on one thread (ggml-backend-meta.cpp:2535-2562). With B50LINK=2 this does not block, so
  the host can run ahead. That fits B50LINK=2 adding only +1 % on top of the reorder (0553).
- **The DeltaNet chain is already mostly fused.** ADD+UNARY+MUL (alpha + dt, softplus, times A), batched L2_NORM,
  SSM_CONV+SILU, GDN plus the state-snapshot copy, and ADD+RMS_NORM+MUL are all in `ggml_sycl_graph_compute`
  (ggml-sycl.cpp ~6896-7000). The rest is with r3-27bfuse. I do not propose a "GDN megakernel": what is left is ~3 kernels per
  layer.

So in my area the next ideas are one decisive measurement and one bit-identical launch cut that nobody has proposed. I also
attach one optional, gated kernel change. I would rather send two good items than five padded ones.

---

## 1. Pass anatomy without per-op sync: VTune xpu-offload on the live server path (flags only, gate for 5+ held items)

**Goal.** Split the ~37 ms non-weight remainder into three parts: GPU busy on small kernels, GPU idle around exchanges, and
GPU idle between the four decodes of a pass (verify, catch-up, draft 1, draft 2). Every held decode item waits on that split:
r1 #5 step 2 (both draft steps in one graph), r2 opus-1 #3 (same-input pairs), r3 #3 / r4 #10 (filling the exchange bubble),
r1 2(d) (host gap), and idea 2 below. The per-op profile cannot do this split, because it syncs after every op.

**Expected gain.** None by itself. It decides where the next ~10-20 % comes from, and stops seats being spent on <= 1 % items
(for example device top-k, see above).

**Effort.** S (script only). **Risk.** Low. VTune adds overhead, so read shares and counts from it, not t/s.

**Files.**
- New `tools/pass-anatomy.sh`, modelled on `tools/moe-profile.sh` (which already ran `vtune -collect xpu-offload` in job
  0042-0132). Run `llama-server` with the 27B frozen argv from `tools/live_run.py build_run_argv` (measured_best env), not
  `llama-bench`, because llama-bench has no MTP loop.
- Start paused (`vtune -collect xpu-offload -start-paused -r /work/vt-27b-4k -- /app/llama-server ...`). The client sends the
  ae-speed 3.6K prompt, waits for the first token, runs `vtune -r ... -command resume`, decodes 256 tokens, then runs
  `-command stop`. Do the same at 32K (prefill ~110 s, not profiled). Skip 128K: its prefill is 530 s.
- Reports: `-report hotspots -group-by computing-task -format csv` per card, plus `-report summary`.
- New `tools/pass_anatomy.py` (stdlib) turns the CSV into the per-pass numbers below. Divide by the pass count from the
  server's `draft acceptance` and `dft decodes/pass` lines.
- Before queueing, check that the image has `/opt/intel/oneapi/vtune` (the 0132 image `llama-sycl:459ab1cd-combo-b50` did).
  If it does not, build a derived tag with master's build script. Do not change the measured image itself.

**Outputs (put a table in `research/R5-PASS-ANATOMY.md`).**
- Per card: summed kernel time per pass versus wall pass time, which gives GPU-busy %.
- Kernel instances per pass by name, and the top 20 non-mat-vec kernels by time.
- Count and total time per pass of `zeCommandListAppendMemoryCopy` and `zeEventHostSynchronize`.
- Time of the four decodes (from host task boundaries) and the idle gaps between them.

**GPU check.** One job of <= 25 min, model 27B, no A/B.

**Decision rules (written down before the run).**
- If GPU busy is >= 90 % per card, the remainder is kernel time. Then rank idea 2, r3-27bfuse and r2 opus-1 #3 by the
  measured instance counts, and close r1 #5 step 2.
- If more than 8 ms per pass of idle sits between decodes, r1 #5 step 2 meets its gate. Size it from the measured gap.
- If more than 6 ms per pass of idle sits next to allreduce copies, size r4 item 7/10 (copy engine plus pre-dequant) and
  r3 #3 (L2 fill) for decode with that number, not with a guess.
- Also report the ratio of the synced per-op profile to the unsynced kernel time per op class. That ratio corrects every
  earlier estimate built on prof-report.md.

(Overlap: council r5 opus-3 #1 proposes a split timeline at the existing sync points for Flash-Next's CPU hand-offs. This item
is the 27B tensor-split pass. The script can take a Flash-Next arm later.)

---

## 2. Quantize each shared activation once, and merge ssm_alpha + ssm_beta on the 27B (bit-identical)

**Finding.** Every mat-vec quantizes its own src1 to q8_1. `ggml_sycl_op_mul_mat` allocates `src1_ddq` and runs
`quantize_row_q8_1_sycl` on every call (ggml-sycl.cpp:3855-3861). The MMVQ dispatch picks the plain or the SoA layout per
weight (:5425-5432), and the fused GLU and MUL_MAT_ID paths quantize again inside (:5471-5473, :5503-5505, :5640-5642,
:5834-5841). Nothing caches it: there is no reuse anywhere in ggml-sycl (grep). The 27B feeds one activation into several
mat-vecs:
- **48 DeltaNet layers:** `attn_norm` output -> `wqkv`, `wqkv_gate` (models/qwen35.cpp:241-246), `ssm_beta`, `ssm_alpha`
  (:354-366). That is 4 quantizations of the same vector, 3 of them redundant.
- **16 full-attention layers:** `build_qkv` -> Q(+gate), K, V (:275). 2 redundant.
- **MTP layer:** the same as a full-attention layer (:558-588), in each of the ~3 draft decodes.

That makes **~176 redundant quantize kernels per verify pass per card**, plus ~6 per draft decode. Separately,
`ssm_alpha` and `ssm_beta` are 5120x48 q8_0 (24 rows per card). Each is a whole mat-vec launch that fills 24 sub-groups on a
1,024-thread GPU (mmvq.cpp:1040-1066: one row per sub-group). That is 96 such calls per pass. q8_0 as a class runs at
~61 GB/s, 1.67 ms per pass on dev0 for ~0.1 GB (q6k-prior-profile.txt), so these calls are bound by launch and latency, not
bandwidth.

**Change.**
- (a) **Quantize once.** In `ggml_backend_sycl_graph_compute` (the node loop at ~ggml-sycl.cpp:6896), add a pre-pass over the
  graph. It finds MUL_MAT nodes that read the same src1 tensor (same `data`, `ne`, `nb`), where no node in between writes the
  bytes of that src1 (check `dst->data`/`view_src` overlap), and that ask for the same q8_1 layout (plain or SoA). The pre-pass
  gives them a share id. The first consumer quantizes into a pool buffer that is held until the last consumer in the group. The
  others pass `src1_ddq` straight in. Wiring: a per-call `ggml_sycl_q8_cache` lookup in front of the quantize at :3855, plus
  the same lookup in the fused GLU and XMX entry points (:5471, :5503, :5640) so that one group can span the fused and unfused
  paths. The pre-pass result is cached per graph and recomputed when the graph changes; graph reuse is on, 227 of 228 passes
  reused. Switch `GGML_SYCL_Q8_SHARE`, default 0.
- (b) **alpha + beta as one mat-vec.** Port the alias merge from branch r2-fnalias (6c01d7c3: "alias 96/36 confirmed" for
  Flash-Next) to `qwen35` for `ssm_alpha` + `ssm_beta`. Both are q8_0 5120x48 with the same input. Do it as one 5120x96 view at
  load, split by `ggml_view` after the mat-vec, so each card keeps its 24 + 24 rows together. The Flash-Next merge was dropped
  for a speed gate, not for correctness. On the 27B, this plus (a) removes 48 mat-vecs and 48 more quantizations per pass per
  card. Switch: the r2-fnalias one, extended to qwen35.
- Optional (c), only if item 1 shows small-row mat-vecs >= 1.5 ms per card per pass: split-K for weights with <= 64 rows per
  card (several sub-groups per row and an SLM reduction). Not bit-identical (summation order), so it gets its own switch and
  ships on G2.

**Expected gain.** I estimate a q8_1 quantize of 3x5120 floats at ~4 us of GPU time including the back-to-back gap, and a
24-row q8_0 call at ~8-12 us on top of its quantize. (a) saves ~176 x 4 us ~ 0.7 ms per card per pass. (b) saves
~48 x 10 us ~ 0.5 ms. Together that is **~1.0-1.5 ms of ~87 ms, +1.2-1.8 % 27B decode** (both cards save it in parallel). The
MTP draft decodes and Flash-Next's dense/attention parts get the same treatment for free; I claim nothing there before item 1.
These per-kernel costs are estimates. Item 1 replaces them with measured instance times before anyone quotes a gain.

**Effort.** S-M (a pre-pass of ~120 lines C++ and 4 call sites; (b) is a port). **Risk.** Low to medium. The danger is reuse of
a stale buffer if the overlap check misses an in-place writer, so the pre-pass refuses any group with a VIEW/CPY/SET_ROWS
writer in between, and a debug mode (`GGML_SYCL_Q8_SHARE=2`) quantizes anyway and memcmps the result against the shared one.
**C++ scope** (wiring and a pre-pass; no new math).

**Tests.**
- `tests/test-backend-ops.cpp`: a new case with 3-4 MUL_MATs sharing one src1, with mixed weight types (q5_K, iq4_xs reordered,
  q8_0) and mixed reorder state, at n = 1, 3, 8. Switch 0 vs 1 **bitwise equal** on SYCL0 and SYCL1. Add the same case with an
  in-place ADD into src1 between two consumers: the pre-pass must not share.
- A qwen35 alias test: alpha and beta outputs bitwise equal to the unmerged pair.
- `GGML_SYCL_Q8_SHARE=2` on a 27B smoke run: zero memcmp mismatches.

**GPU check.** No new job if r3-27bfuse is still open: put both switches into its branch and its one 27B ABAB (0750 or its
follow-up), with greedy 3 x 512 byte-identical per switch (MTP on; same draft shapes, so identity holds) and an item-1-style
instance count before and after. Otherwise one 27B job of <= 40 min: identity, then ABAB @4K.

**Ship.** Byte-identical. The combined small-launch branch is >= +1.5 % @4K in both pairs, or this item alone is >= +1 % in
both pairs with short decode not below -0.5 %. Smoke >= 9.

---

## Notes for running or accepted items (no new work)

- **r1 #11, the 27B draft-head trim under tensor split, is the largest unclaimed MTP lever.** By the numbers above, a draft step
  is ~3.3-4 ms and ~2.6 ms of that is the 248,320-row head. At 98,304 rows a pass saves ~3 ms (+3-4 %), and the verify stays
  exact. It is accepted, but nobody is on it for the 27B. The Flash-Next port (5f7a396) is built and its d-trim job is last in
  r1-flagsweep-fn's order. 017a's assert (`size % chunk_size_full`, ggml-backend-meta.cpp:1709) is the known blocker.
- **MTP n = 3 / p-min on the reorder default (S1.5 / P2):** 3-row calls now cost ~1.13x of one row, so the -5 % from 041a is
  stale. 0563's own data shows p-min 0.75 raises prose acceptance 0.607 -> 0.829 for +2.5 ms per pass. That trade should be
  re-measured in tokens per second, not in acceptance.
- **r4-fadpas (F16 K/V in the DPAS kernel):** for its 128K target, the KV byte floor is ~19 ms per card per pass
  (16 layers x 2 KV heads x 512 dims x 2 B x 129K); today it is ~39 ms. Both numbers are worth putting in its report.
- **r2 #10 (windowed MTP draft attention):** at 128K each draft step pays a full 1-row FA over the draft KV (~3 ms by the
  target's 1-row call). With ~3 draft decodes per pass that is ~8 ms of a ~250 ms pass (~3 %). It is still worth doing after
  fadpas.

## Checked, not proposed

- **Device top-k / GPU sampling under tensor split:** <= ~1.3 % (benchmark above). The 021b `-bs` row was refused under
  tensor split and measured nothing.
- **CPU one-pass top-k (exact):** -40 % of 0.75-1.2 ms per pass, ~0.4 %. Not worth a seat; anyone can use the benchmark code.
- **Per-device enqueue threads in the meta backend:** not useful while B50LINK=2 lets the host run ahead. Revisit only if
  item 1 shows the GPUs starve between kernels inside a segment.
- **More exchange protocol work:** the relay's remaining cost is a host memcpy plus one wake per exchange (~1 % at best). The
  shared-context form needs cross-device barriers, which abort (ITERATIONS 05:25Z of 11-13). P2P is absent. Replicating the
  DeltaNet mixer to save one allreduce per layer costs ~35 MB of extra reads per layer per card (~175 us), against ~50 us
  saved. Parallel-residual style merging changes the model. The b50-link items already cover this area.
- **DeltaNet decode megakernel:** most of the chain is already fused (see above). What is left is with r3-27bfuse.
- **Recompute-on-reject for the GDN state snapshots** (write 1 state per verify instead of 3): it would save ~150 MB of writes
  per card per pass (~0.8 %) and ~300 MB of VRAM, but it needs a new rollback path in llama-memory-recurrent and the
  speculative loop. Too risky for < 1 %.
- **RMS_NORM launch shape:** one 1,024-thread work-group per 5,120-wide row (norm.cpp:399-432). Nothing is wrong with it; its
  synced 14-21 us per call is the profile's overhead, which item 1 will confirm.
- **KQ mask fill at long context:** one full n_kv scan per sequence per decode (llama-kv-cache.cpp:1717-1880), at ~0.3-0.5 ms
  at 128K x 4 decodes per pass. That is ~1 % of a 128K pass. Not proposed.

## Order

1. Item 1 (one job of <= 25 min, script only): it decides every held decode item in this and earlier rounds.
2. Item 2 (a)+(b), code now, folded into r3-27bfuse's ABAB. (c) only on item 1's number.
3. Seat the 27B draft-head trim (r1 #11) if the lead agrees it is unstaffed. Per GPU minute it is the best MTP lever left.
