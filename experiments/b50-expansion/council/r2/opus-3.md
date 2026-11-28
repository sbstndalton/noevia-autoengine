# Council r2, member 3 (Opus): MoE / Flash-Next (CPU experts, RAM cache, expert placement, prefetch, determinism)

Read-only round: no GPU, containers or evalq jobs. I read the cited code on master (`autoengine/engine/llama` at 2a55a25),
the Flash-Next VTune profile of b50-opus-s0 job 0504 (`agents/b50-opus-s0-files/profile/flashnext-default.{summary.txt,tasks.csv}`,
llama-bench, no MTP, ncm 42, 50g, prewarmed), and the GGUF headers of the Flash-Next IQ3_XXS and its MTP draft. I read the
headers with a small pure-Python parser (header only, no weight bytes). Labels: [M] measured in an existing log, [C] code
or header read, [D] arithmetic from [M]/[C], [E] my estimate.

Not repeated (planned, staffed, measured or rejected): r1 items 1-14 (offload cutoff, threads, sparse FA, -ub 4096, prewarm,
dynamic CPU MUL_MAT_ID split, pinned/overlapped prefill upload, determinism bisect), S0.3/S0.4 lock, S1.1-S1.8 (residency
ladder, hotx pin, per-layer profile, placement policy, p-min, hot/cold overlap, device MoE scheduler, re-rank), next-layer
prefetch (b50-prefetch measured it at < 1 %), the bf16nc multi-column BF16 kernel (autoengine, 0531 queued), the IQK/R4 CPU
kernels (engines 7, research-1 #3/#5), and the qwen4exp draft-head trim (opus-1 #5; numbers for it in the notes).

| # | Idea | Phase | Expected gain | Effort | Output |
|---|---|---|---|---|---|
| 1 | Alias-merge the hyper-connection `down`+`inject` (and `ssm_alpha`+`ssm_beta`) at load: the model already has the merged graph path, but this GGUF ships them separately | FN decode, all contexts | **+5-6 %** decode (4.6-5.1 ms per token) | S | bit-identical |
| 2 | Hoist the shared expert in front of the CPU-expert split, so the GPU runs it while the CPU runs the routed experts | FN decode | +2-3 % [E] | M | bit-identical |
| 3 | Async CPU<->GPU hand-off: SYCL `cpy_tensor_async` for host buffers, one event per CPU split, plus a SYCL port of `moe-weighted-reduction` | FN decode | +3-5 % [E], gated on a measured hand-off cost | M | bit-identical (B: if no FMA contraction) |
| 4 | The repacked IQ4_NL CPU experts are cached twice: drop their file pages after repack, and exclude them from prewarm and residency | FN RAM, cold start, stability | 5.7 GiB more memcg room, prewarm reads 17 % less, fewer evictions | XS-S | none |
| 5 | Mark consumed PLE n-gram pages `MADV_COLD`, so long prompts and sessions evict them, not experts | FN long sessions | keeps expert residency; small speed, gated | S | none |

---

## 1. Alias-merge `hc_*_down` + `hc_*_inject` (and `ssm_alpha` + `ssm_beta`) at load time

**Evidence**
- [M] VTune 0504: the three hottest GPU kernels are BF16 DMMV (`convert_mul_mat_vec_bf16_sycl`). A sub-group of 16 lanes
  handles one row, so the global size divided by 16 is the row count:

  | global size | rows | tensor | calls | avg | per token (96 calls) |
  |---|---|---|---|---|---|
  | 64 | 4 | `hc_{attn,ffn}_inject` (10240 x 4) | 3,168 | **48.2 µs** | 4.6 ms |
  | 5,120 | 320 | `hc_{attn,ffn}_down` (10240 x 320) | 3,201 | 49.8 µs | 4.8 ms |
  | 163,840 | 10,240 | `hc_{attn,ffn}_up` (320 x 10240) | 3,234 | 38.6 µs | 3.7 ms |

  - The window holds about 33 decode tokens: 7,405 host syncs / 231 per token, and 3,168 / 96 calls.
  - The 4-row inject mat-vec reads 80 KB in 48 µs, about 1.7 GB/s. That is pure latency: one sub-group walks K = 10240
    with 160 dependent steps. It costs as much as the 320-row down, which reads the same input.
- [C] The model has a merged path for exactly this pair: `create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, ...)`
  (qwen4exp.cpp:254-259), and `build_hc_mix` runs one mat-mul over the down rows followed by the inject rows (:368-377).
  This GGUF has no merged tensor. `create_tensor(..., TENSOR_NOT_REQUIRED)` returns null, so both mat-muls run.
  - Correction to opus-1 #3 ("Flash-Next: none on the trunk, already merged"): the code path exists, but the shipped
    file does not use it.
- [C] Header read: for all 96 pairs, `inject` is BF16 and starts exactly at `down.offset + nbytes(down)`
  (6,553,600 B, so no alignment pad). The merged {10240, 324} tensor is therefore a byte range that already exists in
  the file: no copy and no extra VRAM.
- [C] `ssm_alpha` and `ssm_beta` (BF16 2560 x 48, 36 DeltaNet layers) are adjacent the same way (36/36). The merged path
  exists too (`ssm_beta_alpha_cat`, qwen4exp.cpp:280, 1108-1116), but it expects beta first and the file has alpha first.
  So it needs the two view offsets swapped.
- [C] dmmv.cpp:244-262: one sub-group per row, `GGML_SYCL_MMV_Y` rows per work-group, and the same loop for every row.
  A merged call therefore computes every row with the same arithmetic as the separate calls. The build is
  `GGML_SYCL_F16` (src1 is converted to half per call), so the merge also removes one src1 conversion per pair.

**Change** (switch `LLAMA_ALIAS_MERGE=1`, default off)
- `src/llama-model-loader.cpp`: after `weights_map` is built (~:744), add `alias_concat(a, b, merged)`. If `a` and `b`
  have the same file, type and `ne[0]`, and `b.offs == a.offs + nbytes(a)`:
  - add a meta tensor `{ne0, ne1a + ne1b}` named `merged` to `ctx_meta`, plus a `weights_map` entry at `a.offs`;
  - count `a` and `b` as consumed, so the created-vs-expected tensor check and the byte/element totals still add up.
  - Then `load_all_data` reads one contiguous range on both the mmap and the read path, and `AE_LOAD_HYGIENE`'s
    `dontneed_fragment` covers it unchanged.
- `src/models/qwen4exp.cpp` `load_tensors`: call it for `blk.N.hc_{attn,ffn}_{down,inject}` -> `hc_*_down_inject`, and for
  `ssm_alpha`/`ssm_beta` -> a new `LLM_TENSOR_SSM_ALPHA_BETA_ALIAS`. In `build_layer_attn_linear` (~:1108), the alias
  variant takes alpha at offset 0 and beta at `num_v_heads` rows (the views swap, nothing else).
- Skip the alias under `-sm tensor` (Flash-Next uses layer split; the 27B has no hc tensors).
- `src/llama-arch.cpp`: tensor info for the alias name. Strided views are fine: the SYCL unary ops take strided input
  (element_wise.cpp:643, non-contiguous branch), and `inject` goes through `ggml_sigmoid`/`ggml_scale` before
  `hc_post`, so `hc_post` sees a contiguous tensor.

**Expected**
- [D] 96 inject calls x 48.2 µs = 4.6 ms per token removed. The merged down grows by 4 of 320 rows (+0.06 ms). The 36
  alpha/beta merges save another ~0.4-0.5 ms [E: ~12 µs per latency-bound launch].
- Head off: 86 ms -> ~81 ms per token, **+5-6 %**.
- Head on: the 3-row verify takes one BF16 GEMM chain per pair today (oneDNN; bf16nc later), so it saves at least the
  same 4.6 ms per ~110 ms pass: **>= +4 % @4K**, and the same in absolute terms at 128K (GPU-side, not context-bound).
- It stacks with bf16nc: the merge removes launches, bf16nc speeds up the remaining ones.

**Effort** S (~60 lines of C++, loader plus model; no kernel change). **Risk** low: the tensor-count bookkeeping is the
only subtle part, and a mismatch fails loudly at load.

**Test that proves it**
1. Unit (CPU-only build is enough for the loader; SYCL0 for the math): a `test-backend-ops`-style case, MUL_MAT bf16 with
   m = 324 vs m = 320 and m = 4 on the same src1, k = 10240, n = 1..3. The merged rows must be bitwise equal to the
   separate outputs on SYCL0 and SYCL1.
2. Load: log `aliased 96 hc down+inject, 36 alpha+beta`; VRAM per card within 1 MiB of off; load time unchanged.
3. Identity: b50-prefetch found that Flash-Next prompts of 37-47 tokens are bit-identical across fresh launches
   (0517 A/A, 12/12). Run that prompt set, greedy 256 tokens, alias 0 vs 1, head off and head on: byte-identical text
   and logprobs. This is a real identity gate on Flash-Next despite its nondeterminism elsewhere.
4. Op profile (r1 item 2's Flash-Next profile job): no 4-row BF16 DMMV left, and 96 + 36 fewer launches per token.
5. C1 ABAB @4K and short: >= +3 % in both pairs, smoke >= 8.

**Note for the bf16nc owner (no new item):** the 320-row down runs at 132 GB/s and the 4-row inject at 1.7 GB/s.
One sub-group per row underfills the B50 below ~1,000 rows. bf16nc keeps one sub-group per row. A split-K variant
(2-4 sub-groups per row, ordered tree reduction) for nrows < 1024 would cover the router (512), `hc_down` (320),
the merged alpha/beta (96) and the shexp gate (1). That is ~2-3 ms more per token [E], and it is not bit-identical.

## 2. Hoist the shared expert in front of the CPU-expert split

**Evidence**
- [C] `build_layer_ffn` (qwen4exp.cpp:1222-1268) builds the routed MoE first, then the shared expert. The shared expert
  is `build_ffn` on `cur` plus `ffn_gate_inp_shexp` (BF16, one row), sigmoid and mul, followed by `add(moe_out, ffn_shexp)`.
  The shared expert reads only `cur`, the FFN input, which the GPU split before the CPU experts already produced.
- [C] With ncm 42, the scheduler makes, per CPU layer: GPU split A (... router, top-k), CPU split C (MUL_MAT_ID up,
  gate, GLU, down), then GPU split B (weights, adds, **shared expert**, combine, next layer). So the shared expert runs
  only after the CPU finishes, and the GPU sits idle during C.
- [C] The fork already has the overlap mechanism: `ggml_backend_sched_prefetch_inputs` (ggml-backend.cpp:2167-2218)
  copies the next split's inputs asynchronously with one event, "so a CPU split runs while a GPU split computes, if it
  reads only the results of the earlier splits". It never fires here, because C's inputs are written by A, the split
  right before C.
- [D] Shared-expert chain per layer: three 640 x 2560 mat-vecs (mixed IQ3_S/IQ4_XS/Q4_K/IQ4_NL/type 42), a one-row BF16
  gate (latency-bound like the inject above), GLU, sigmoid, mul: 6-7 kernels, ~40-60 µs [E]. The CPU part is ~0.6-1.0 ms
  per layer (25-41 ms per token / 42, from the 0504 split of the 86 ms token), so the shared expert fits under it.

**Change** (switch `GGML_SCHED_HOIST=1`, default off; generic, not model code)
- In `ggml_backend_sched_split_graph`, after the backend assignment and before the allocation, find each pattern
  A (GPU) -> C (CPU) -> B (same GPU as A). Take the nodes of B that have no ancestor in C inside B; that set is closed
  under predecessors, so moving it is a valid topological order. Move them into a new split A' on A's backend, inserted
  between A and C.
- Then, while computing A', `prefetch_inputs` finds C's inputs computed by A and not written by A'. It issues async gets
  and records one event. C waits on that event only, and the GPU runs A' (the shared expert) during C.
- The allocator runs on the reordered graph, so buffer reuse stays consistent. Graph reuse (`prev_node_backend_ids`)
  sees a deterministic order.
- This is also S1.6's mechanism. A hot-expert GPU pass (hotx) reads `cur` and remapped ids from A, so it becomes
  hoistable the same way, with no extra code.

**Expected** [E]: 1.7-2.5 ms per token of shared-expert time hidden behind the CPU (42 layers x 40-60 µs), plus ~2 fewer
host syncs per CPU layer (one event instead of per-input synchronize + blocking copy): **+2-3 % decode**, head on or off.
It helps every n-cpu-moe model with a shared expert.

**Effort** M (~120 lines in ggml-backend.cpp). **Risk** medium: the split bookkeeping (`splits_capacity`,
`GGML_SCHED_MAX_SPLIT_INPUTS`, graph reuse). No numeric risk: the same kernels run on the same inputs.

**Test**
1. `GGML_SCHED_DEBUG=2` on one Flash-Next load: 42 A' splits per pass, each containing only shexp nodes.
2. New `tests/test-sched-hoist.cpp` (SYCL0 + CPU, one evalq job): random small graphs with a CPU-only op between GPU ops,
   plus the exact MoE+shexp pattern; outputs bitwise equal with hoist 0/1, and an injected delay on the GPU queue
   leaves them equal.
3. Identity on the 37-47-token prompt set (see item 1), head on and off.
4. VTune or op-profile timeline: GPU idle per CPU layer down by roughly the shared-expert time; host syncs per token
   below 231.
5. C1 ABAB @4K: >= +2 % in both pairs.

## 3. Async CPU<->GPU hand-off: `cpy_tensor_async` for host buffers, one event per CPU split, fused MoE combine

**Evidence**
- [C] ggml-sycl.cpp:7366: `.cpy_tensor_async = NULL` (the old function is commented out, "TODO: update for the new
  interface"). Every SYCL<->CPU input in `ggml_backend_sched_copy_input` (ggml-backend.cpp:2153-2161) therefore takes the
  sync path: `ggml_backend_synchronize(input_backend)`, then an event sync or `synchronize(split_backend)`, then a
  blocking `ggml_backend_tensor_copy` (memcpy + wait).
- [C] The CPU backend's compute buffer is device 0's SYCL host (pinned) buffer (llama-context.cpp:667-674), so async DMA
  from and to it is safe.
- [M] 0504: 231 host syncs per token; ~180 H2D copies per token [D: 7,127 H2D calls minus ~1,170 load-staging chunks
  (9.77 GB / 8 MiB), over ~33 tokens]; ~45 D2H per token. That is ~5.5 syncs and ~4 copies per CPU layer, for ~110 KB
  of data.
- [C] After the CPU split, the GPU runs `mul(experts, weights)` and n_used - 1 = 9 ADDs (llama-graph.cpp:2797-2828). The
  SYCL ADD+ADD pair fusion (fusion.cpp:241-257) halves the adds, so ~6 small kernels per MoE layer remain on the critical
  path right after the H2D. The tree has the upstream CUDA fusion for exactly this (`ggml/src/ggml-cuda/moe-weighted-reduction.cu`,
  MIT); SYCL has none.

**Change**
- A (`GGML_SYCL_ASYNC_HOSTCPY=1`):
  - `ggml_backend_sycl_cpy_tensor_async` for host buffer -> this device's SYCL buffer, and for SYCL -> host buffer, on
    the in-order queue with no wait. SYCL -> other-device SYCL stays false (b50-link's area).
  - In `copy_input`, when the split backend is the CPU, enqueue `get_tensor_async` for all inputs from the same SYCL
    backend, then record one event and wait on it once before the CPU graph runs. This is `prefetch_inputs`, extended
    to inputs the previous split wrote, enqueued after that split's compute.
  - Guard: before the next CPU split overwrites host memory that an H2D still reads, event-sync the last H2D. It is
    normally done already, because data flow orders it. Reuse events, don't create one per copy (the L0 event-leak
    note at ggml-sycl.cpp:8380).
- B (`GGML_SYCL_MOE_REDUCE=1`): port `moe-weighted-reduction` to `ggml-sycl/moe-weighted-reduction.cpp`. Add a matcher in
  `ggml_backend_sycl_graph_compute` next to the ADD+ADD fusion (ggml-sycl.cpp:6916) for MUL -> views -> ADD chain:
  one kernel per MoE layer instead of ~6. For byte identity, sum in expert order in f32 with the product rounded before
  the add (no FMA contraction, `#pragma clang fp contract(off)`), as the unfused ops do.

**Expected** [E]
- A: removes ~4 blocking round trips per CPU layer (~170 per token). A tiny blocking copy plus its wait on L0 costs
  ~10-25 µs end to end, so 2-4 ms per token.
- B: ~240 fewer kernels per token at ~3-4 µs each, ~0.8-1 ms.
- Together **+3-5 % decode**.
- The 17 ms per token in `zeEventHostSynchronize` is mostly real waiting for the GPU (b50-lead 00:40Z), so only the
  per-copy overhead counts. Gate on it.

**Effort** M. **Risk** medium for A (the li72 stale-data class), low for B.

**Test**
1. Gate first: S1.3's per-layer profile, or one VTune timeline of the frozen config. Build A only if wall per pass minus
   GPU kernel time minus CPU-split time >= 3 ms per token.
2. `test-backend-ops`: fusion case (n_embd 2560, n_used 10, n_tokens 1..3) byte-equal with B 0/1.
3. Fault injection for A: a host task that sleeps on the queue before each async copy gives identical output; with the
   switch off, everything takes today's path.
4. Identity on the 37-47-token prompts; host syncs per token <= 100 in VTune.
5. C1 ABAB @4K: >= +2 % in both pairs per part.

## 4. The repacked IQ4_NL CPU experts are cached twice

**Evidence**
- [C] With `--n-cpu-moe`, the expert tensors of layers < 42 are overridden to the CPU buffer type, and
  llama-model-loader.cpp:1357-1360 "when overriding to a CPU buffer, consider the extra buffer types" picks the first
  CPU buffer type that supports the op.
  - For IQ4_NL on AVX2 with `ne[1] % 8 == 0` that is CPU_REPACK `iq4_nl_8x8_q8_0` (repack.cpp:5077-5081).
  - Its `supports_op` accepts 3-D MUL_MAT_ID (:5213).
  - The bench record says `repack: true`, and the hot-experts test already notes "iq4_nl_8x8 host experts".
- [C] Header read: `ffn_down_exps` is IQ4_NL (640 x 2560 x 512) in 13 of the 42 CPU layers (0, 2, 4, 28-32, 34, 35,
  37-39). The other 29 are type 42 (Q2_0); gate/up are IQ2/IQ3 grid types (no repack).
  - So 13 x 471.9 MB = **6.13 GB (5.71 GiB)** is copied into anonymous memory at load, and the engine never reads those
    file pages again.
- [C] `AE_LOAD_HYGIENE` drops file pages only for non-host buffers (llama-model-loader.cpp:1863). CPU_REPACK is a host
  buffer, so the 5.71 GiB of source pages stay in the page cache.
- [C] `cachectl` classifies every expert tensor of a layer < ncm as `cpu_experts` (rust/cachectl/src/lib.rs:55-62).
  - So prewarm reads the 5.71 GiB too: 17 % of the 34.08 GiB, consistent with 0504's "34.6 GB in 19.5 s".
  - Residency and G0 count those pages as needed.
- [D] Inside the 50g memcg (46.6 GiB), today's CPU-expert footprint after prewarm is 34.08 GiB of page cache plus
  5.71 GiB anonymous = 39.8 GiB. The real need is 28.37 + 5.71 = 34.08 GiB.
  - 5.71 GiB of the cap is dead page cache, so reclaim starts evicting live expert pages that much earlier.
  - That is the li73 "40g cannot hold 36.6 GB of experts + 3.8 GB dense" margin, and a plausible part of the
    CACHE-UNSTABLE runs (0526: majflt 240-350k in the measured windows).

**Change**
- (a) llama-model-loader.cpp:1862-1865: under `AE_LOAD_HYGIENE`, drop the file pages after **any** copy out of the
  mapping (the `ggml_backend_tensor_set` branch), not only for non-host buffers. Data that lives in a repack, host or
  device copy has dead file pages either way.
- (b) Log one line at load: `repack: N tensors, X GiB anonymous`.
- (c) `rust/cachectl`: new class `cpu_repacked` (prewarm and residency skip it). Mirror the predicate of
  `ggml_repack_get_optimal_repack_type` for AVX2 (IQ4_NL / Q4_0 / Q4_K ... with rows % 8 == 0) unless the plan says
  `--no-repack`. `ae-plan` passes the repack flag; Python parity; tools/g0_report.py prints the class.
- (d) Settle repack vs plain once: in r1 item 8's CPU microbenchmark, run the IQ4_NL down shape (640 x 2560, n_used 10,
  n = 1..3) with `iq4_nl_8x8` vs plain `vec_dot`. If plain is equal or faster, prefer `--no-repack`: it saves the
  5.71 GiB anonymous copy and the load-time repack. Plain sums in a different order (hot-experts test: 6.1e-5), so it
  goes through the quality gate.

**Expected**
- (a)-(c): +5.7 GiB of real memcg headroom; prewarm reads 17 % less (19.5 s -> ~16 s before r1 item 3's parallel prewarm;
  the saving scales with it); correct residency/G0 numbers; fewer evictions under the cap, which is the warm/cold swing
  this whole lane fights. Speed: equal in a clean C1 run, better in sessions that fill the cap.
- It may also let the cap drop from 50g to ~45g at equal speed, leaving that RAM to the production services.

**Effort** XS (a, b) + S (c). **Risk** none to output for (a)-(c). Per r1-flagsweep-fn, the image needs a rebuild for (a).

**Test**
1. One load with the default log level: confirm the CPU_REPACK buffer (~5.7 GiB) and the 13 tensors. If it is absent,
   drop this item: then the double cache does not exist.
2. Host-only: `cachectl residency` by class plus memcg `memory.stat` (file vs anon) after load and after prewarm, fix
   off/on. With the fix, the 13 down ranges show ~0 resident pages and file pages drop by ~5.7 GiB.
3. Prewarm bytes and seconds, ABAB under `ionice -c3`.
4. C1 ABAB @4K at 50g: within noise or better, and majflt in the measured windows lower. Then the same arms at 45g:
   with the fix, speed within 3 % of 50g. That proves the headroom.

## 5. PLE n-gram pages `MADV_COLD` after use

**Evidence**
- [C] qwen4exp.cpp:1340-1376: each token gathers 16 rows (n-gram 2 and 3, 8 heads each) of the 27.08 GiB
  `per_layer_token_embd`. Each row is 90 B (160 IQ4_NL), at a hashed position, so each lookup touches its own 4 KiB
  page (`MADV_RANDOM`, r1 #5).
- [C] The rows are prefetched one step ahead (`llama_prefetch_rows`, :1373), so a PLE miss is cheap. An expert miss is a
  synchronous 1.67 MB read inside the CPU mat-mul.
- [D] Each processed token can add 16 pages (64 KiB) of page cache to the memcg. A 64K-token prompt adds up to 4 GiB,
  128K up to 8 GiB. The slack beside the experts is ~5-7 GiB (more after item 4).
  - LRU sees a one-touch PLE page and a rarely used cold expert page alike, so long prompts and long sessions evict
    expert pages.
  - Short C1 runs (~1 GB of PLE faults per window) never reach the cap, which is why no benchmark has shown it.

**Change** (switch `LLAMA_PLE_COOL=1`)
- Keep the last ubatch's PLE row indices in `llm_graph_input_qwen4exp_ple`. At the next `set_input`, call a new
  `llama_cool_rows` (llama-impl.cpp, the twin of `llama_prefetch_rows`) on them: `MADV_COLD` on each distinct page,
  batched with `process_madvise` (up to 1024 iovecs per call).
- The pages stay cached; they are just the first to go under pressure.

**Expected** [E]: nothing in short runs; in long sessions and after 32K-128K prompts the expert residency stays at its warm
level instead of decaying. Cost ~1-16 syscalls per token (< 20 µs).

**Effort** S (~40 lines). **Risk** none to output.

**Test** (host + one evalq job, QA data only)
- Arms cool 0/1: 4 x 32K-token prompts back to back, then an @4K decode probe.
- Record `cachectl residency --class cpu_experts` and majflt before and after.
- Ship if residency after the session is >= 0.98 with cool (against the measured drop without), and @4K after the
  session is >= +3 % or major faults <= 0.5x.
- Otherwise drop it: then MGLRU already handles it.

---

## Notes for other items (no new work)
- **opus-1 #5 (qwen4exp draft-head trim):** the draft GGUF's own head is `output.weight` Q6_K 2560 x 248320 = 521.5 MB
  [C, header]. It is read once per draft step, and with n_max 2 that is ~1.04 GB per pass.
  - Trimming to 98,304 rows saves ~0.63 GB per pass, ~3-4 ms of ~110 ms at 150-200 GB/s (+3-4 %), and 315 MB on GPU1.
  - The draft's own experts read only ~36 MB per step, so the head is ~80 % of the draft's bytes.
  - opus-4 #5 (borrow the target's head) and the trim should be sequenced, as opus-4 notes.
- **Identity probe for Flash-Next:** items 1-4 are byte-identical by construction. Use the 37-47-token prompts that
  0517's A/A showed identical across launches as their gate, instead of the A/A-floor gate. Keep the floor gate for
  anything that changes summation order (item 1's split-K note, item 4(d), item 3B with contraction).
- **Determinism:** b50-prefetch's oneDNN lead (E1, `GGML_SYCL_ENABLE_DNN=0` plus a repeat inside one server) is the next
  step. None of my items adds a source of noise.

## Considered, not proposed
- Upload striping over both cards for prefill: GPU1 is PCIe 4.0 x4 (6.8 GB/s, measured.md:124), so it adds ~25 % link
  at best, and r1 item 10 makes upload overlap compute anyway.
- Moving the draft's 512 experts to RAM to free 2.2 GB for two more main layers: the CPU draft cost (~3.6 ms per pass)
  roughly cancels the two layers' CPU saving (~3.7 ms per pass). A wash.
- Router fusion: already in the tree (topk-moe.cpp, the CUDA port).
- Placement by per-type CPU cost: belongs to S1.4 with item 8's per-type numbers.
- More `--poll` / spinning between CPU splits: excluded by the CPU-sharing rule (Kev, Laya and embeddings).

## Order I suggest
1. Item 1 (S, bit-identical, the largest measured gain) and item 4 (a)-(c) (XS-S, memory only) together in one image
   with one identity job.
2. Item 2 (M), gated on item 1's profile showing the shared-expert time.
3. Item 3, after S1.3 or a VTune timeline confirms >= 3 ms per token of hand-off overhead. Part B can go first: it is
   independent and small.
4. Item 5 with the long-session test, after item 4 (it changes the slack).

Seats: items 1 and 4 at Opus medium (one worker, worktree `autoengine-fnalias`); item 2 Opus medium; item 3 Opus high
(stale-data class).
