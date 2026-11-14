# Council r1, member 3 (Opus): MoE / Flash-Next (CPU experts, RAM cache, expert placement, prefetch, determinism)

Read-only round: no GPU, no containers, no evalq jobs. Labels: [M] measured in an existing log, [D] derived by arithmetic
from [M], [C] code read in master (autoengine 4e237d0+, engine/llama), [E] my estimate. Since the inbox note at 09:42Z the
GPUs are free through evalq, so every test below can be queued once its idea is accepted.

Not repeated here (already planned, staffed or rejected): S0.4 lock / G0, hotx pin (S1.2), whole-layer residency and the
ncm ladder (S1.1), `-ub 4096` (li67), router/next-layer prefetch (b50-prefetch, research-1 #3), GPU expert LRU (Unsloth
`--moe-cache`, rejected by measurement), PLE prewarm (forbidden, li73), the plan's IQK CPU micro-benchmark (engines 7),
cold-start prewarm overlap (opus-4 #1), and pinned staging for the SSD tier (research-2 #5, P17).

| # | Idea | Model / phase | Expected gain | Effort | Output change |
|---|---|---|---|---|---|
| 1 | Prefill expert upload: pinned, multi-threaded and overlapped with compute | FN prefill, TTFT on long prompts | 4K prefill 15.9 s → ~9.5 s (+65 %) with pinned uploads; ~6-7 s (~2.3x) with overlap. Claim only ≥ +40 % before measuring | M | none (same data, same kernels) |
| 2 | Separate offload cutoff for MoE experts (the 32-token TTFT cliff) | FN, prompts of 32-~100 tokens | TTFT 1.8 s → ~1.0-1.3 s for 32-63-token turns (-30-45 %) | XS (env) → S | inside the existing ≤31-token path |
| 3 | CPU expert decode threads: dynamic work split across P/E cores, plus a thread/affinity sweep | FN decode (and its ABAB noise) | +5-15 % decode [E]; also less @4K noise | XS (flags) → S | bit-identical |
| 4 | Deterministic top-k, plus a per-node hash bisect tool | FN quality gates | 0 t/s; makes Flash-Next bit-reproducible, so identity gates replace A/A-spread gates | S | removes run-to-run noise |
| 5 | Attribute the "cache-unstable" major faults: the PLE n-gram table faults by design | FN measurement (G0, every ABAB) | 0 t/s; unblocks the G0 verdict and stops false CACHE-UNSTABLE labels | S | none |

---

## 1. Prefill expert upload: pinned, multi-threaded, overlapped with compute

**Evidence**
- [M] 0522 ABAB (`evals/logs/0042-0522-…log`, ~3.66K-token prompt, `-ub 1024`, so 4 ubatches):
  - ncm42 prefill: 224 / 237 t/s.
  - ncm34 `-ts 41,8`: 276 / 264 t/s.
  - Both pairs show +15 %. Decode was inconclusive.
- [M] SIZING-FLASHNEXT.md: CPU-expert bytes are 34.08 GiB at ncm42 and 26.64 GiB at ncm34.
- [C] Op offload fires at ≥ 32 tokens, and each offloaded MUL_MAT_ID re-uploads its experts every ubatch. At 1024 tokens
  the union is all experts: 1 − (1 − 10/512)^1024 ≈ 100 %. So every ubatch uploads the whole CPU-expert set.
- [D] Marginal upload rate: 0.65 s per ubatch saved (4.45 → 3.79 s) for 7.44 GiB (8.0 GB) fewer bytes, so **~12.3 GB/s**.
  At that rate the 36.6 GB per ubatch takes ~3.0 s of the 4.45 s ubatch. **Expert upload is about 2/3 of Flash-Next
  prefill time.** Compute is only ~1.45 s per ubatch.
  - This contradicts the li73 note ("the copy is NOT the limit"). That note assumed link speed; the measured marginal
    rate is half of it.
- [M] The GPU0 link does 26.6 GB/s (measure-nvme row).
- [C] `ggml_backend_sched_backend_id_from_cur` (ggml-backend.cpp:1395-1398, cause "1.off") offloads to the lowest-index
  backend, so every upload goes to SYCL0 over the fast link.
- [C] Why the rate is low:
  - `llama_context::sched_copy_experts` (src/llama-context.cpp:3799) reads the ids with `ggml_backend_tensor_get_async`
    and then calls `ggml_backend_synchronize` (a full queue drain) for every offloaded split.
  - It then calls `ggml_backend_tensor_set_async` straight from the mmap pointer.
  - That lands in `ggml_backend_sycl_set_tensor_async` (ggml-sycl.cpp:6688): a plain `stream->memcpy` from pageable
    memory on the in-order compute queue.
  - So the driver stages each copy itself (one host thread), any non-resident page faults inside the copy, and nothing
    overlaps compute.
  - The pinned staging in `ggml_backend_sycl_buffer_set_tensor` (:910, 4 × 8 MiB slots, one memcpy thread) serves only
    the load path.

**Change** (behind `GGML_SYCL_MMID_UPLOAD=1`, default off)
- (a) **Pinned, parallel source.** Send these uploads through a pinned ring filled by N helper threads. The CPU
  threadpool is idle during an offloaded prefill.
  - Reuse b50-link's upload ring (`rust/b50-link/src/ring.rs`, `GGML_SYCL_B50LINK_RING`). It is already used for SSD-tier
    uploads, with telemetry: 0 reuse-wait spins (ITERATIONS 16:29Z).
  - DMA from the ring on a copy-engine queue.
- (b) **Overlap.** When `n_tokens * n_used / n_expert >= 3`, skip the ids drain: expected unused share ≤ e^-3 = 5 %; at
  ub 1024 the ratio is 20.
  - Upload split k+1's whole host-weight tensor into a second VRAM buffer while split k computes. The compute queue
    waits on the copy's event.
  - Hook it in `ggml_backend_sched_compute_splits` (ggml-backend.cpp:2220). The existing `ggml_backend_sched_prefetch_inputs`
    shows the pattern for activations.
  - Below the ratio, keep today's ids-driven partial copy.
- VRAM: one extra layer buffer of ≤ 0.85 GB on GPU0. In the ncm42 layout GPU0 uses 3.74 GiB (plan Note B).
  - Reserve it before the draft context (the hotx/045b lesson).
  - With `-ub 4096` (li67) the same code still applies.

**Expected [D/E]**
- Upload at link speed: 36.6 / 26.6 = 1.4 s per ubatch, so a 4K prompt takes ~9.5 s instead of 15.9 s (+65 %).
- With overlap: ≈ max(1.45 s compute, 1.4 s upload) per ubatch, so ~6-7 s (~2.3x, ~550 t/s).
- I would claim ≥ +40 % until measured. This also helps the 27B-sized TTFT story: an 8.5 s cold 3.6K prompt is the
  27B's figure, but Flash-Next pays this upload on every long prompt.

**Effort** M: ~250 lines of C++ across ggml-backend.cpp, ggml-sycl.cpp and llama-context.cpp, plus the ring hook.

**Risk**
- Ordering bugs: compute reading a half-filled buffer is the li72 stale-data class.
- VRAM at 128K: GPU1 has only 1.0 GiB of headroom, but the buffer lives on GPU0.
- Pinned ring memory is small (e.g. 4 × 64 MB) and stays inside the 18 GB rule.

**Test**
1. No-model microbenchmark on GPU0, one evalq job:
   - Upload 0.85 GB from prewarmed mmap pages (i) by today's path and (ii) by the ring with 1, 4 and 8 filler threads.
   - Report GB/s. Gate: ≥ 22 GB/s for (ii).
2. Flash-Next ABAB on the frozen config with the flag 0/1 (C1, prewarm before each run):
   - Prefill on the ~3.66K prompt ≥ +30 % in both pairs.
   - Decode within ±2 %, smoke ≥ 8/10, no allocation errors.
3. Output: same data and kernels, so G2 logprobs are identical to flag-off. Until idea 4 lands, judge against the
   Flash-Next A/A floor (top-1 0.989).
4. Ordering proof:
   - A fault-injection build delays copy completion (sleep in the ring's completion path) and must give identical output.
   - A forced ring-allocation failure must fall back to today's path, as b50-link's self-test does.

## 2. Separate offload cutoff for MoE experts (the 32-token TTFT cliff)

**Evidence [M]**
- Prompt-eval times from every `--n-cpu-moe 42 -ub 1024` Flash-Next server log under state/iterations: 8 runs, the first
  3 prompts of each dropped as cold. Medians:

| prompt tokens | n | median prompt time | path |
|---|---|---|---|
| 16-23 | 7 | 592 ms | CPU experts |
| 24-31 | 119 | **678 ms** | CPU experts |
| 32-39 | 49 | **1,811 ms** | offloaded (≥ 32) |
| 40-63 | 56 | 1,758 ms | offloaded |
| 64-127 | 42 | 2,119 ms | offloaded |

- Adding 8 tokens costs +1.1 s; that is the upload, not compute.
- [D] At 38 tokens the union is 1 − (1 − 10/512)^38 = 53 % of experts, about 19 GB at ~12 GB/s (idea 1), so ≈ 1.5 s of
  upload.
- [E] CPU cost grows ~26 ms per extra token (592 → 678 ms), so the CPU path would take ≈ 1.0 s at 38 tokens and ≈ 1.25 s
  at 47. The crossover is around 60-90 tokens.
- [C] `ggml_backend_sycl_device_offload_op` (ggml-sycl.cpp:7945) uses one global `GGML_OP_OFFLOAD_MIN_BATCH` (default
  32). `get_op_batch_size` returns ne[2] for MUL_MAT_ID and 0 for GET_ROWS.
  - In this layout the only host-weight ops are the CPU experts (the PLE GET_ROWS is never offloaded).
  - So the env variable is effectively an MoE-only knob here.
- Chat turns of 32-100 tokens with a cached system prompt are the common case, so this is real TTFT.

**Change**
- Stage 0: env only. `GGML_OP_OFFLOAD_MIN_BATCH` ∈ {32 (control), 64, 96, 128}; no rebuild.
- Stage 1: add `GGML_SYCL_MMID_OFFLOAD_MIN_BATCH` in `get_op_batch_size` / `offload_op`, so that dense host-weight models
  keep 32, and a planner rules.json term per model.
  - Once idea 1 lands the crossover moves down, so the planner should derive it from upload GB/s vs CPU ms/token, not
    hard-code it.
- Stage 2 (optional, M): per-expert split of an offloaded MUL_MAT_ID by route count. Experts with ≥ c tokens in the
  ubatch go to the GPU; singletons stay on the CPU.
  - Reuse the hotx two-pass remap (-1 = the other pass; `sched_copy_experts` already skips -1).
  - The CPU reads a 1.67 MB singleton from RAM faster than the upload moves it.
  - This targets 100-600-token prompts.

**Expected**
- 32-63-token turns: TTFT 1.8 s → ~1.0-1.3 s (-30-45 %).
- No change at 4K (those prompts stay offloaded).

**Effort** XS for stage 0, S for stage 1.

**Risk**
- For 32-T-token prompts the numerics change from the GPU dequant+GEMM path to CPU q8 vec_dot. That is the same path
  every ≤ 31-token prompt already uses, so the risk is low but needs the gate.
- Kev, Laya and the embeddings service share the CPU, so a longer CPU prefill adds load (see idea 3).

**Test**
1. One evalq job on the frozen Flash-Next config, prewarmed:
   - Prompt-length sweep {24, 32, 40, 48, 64, 96, 128, 192} × cutoff {32, 64, 96, 128}, 3 repeats each, interleaved.
   - Gate: at the chosen cutoff, median TTFT is lower than at 32 for every length below it, and not higher above it.
2. Quality: G2 8 prompts (lengths 32-120) at cutoff 128 vs 32. Top-1 and KL within the Flash-Next A/A floor (0.989 /
   0.0008), smoke ≥ 8/10.

## 3. CPU expert decode threads: dynamic work split across P/E cores, plus a thread/affinity sweep

**Evidence**
- [C] Decode: `ggml_compute_forward_mul_mat_id` (ggml-cpu.c:1566). With one row per expert, `chunk_size = 64`:
  - gate/up has nr0 = 512, giving 8 chunks; down has nr0 = 2560, giving 40.
  - Both are below `nth*4 = 64`, so the code falls back to `nchunk0 = nth` = 16 equal slices per expert.
  - Every thread takes exactly one slice and `break`s (`nth >= nchunk0*nchunk1`), so there is no work stealing.
  - Every expert op therefore finishes at the speed of the slowest thread.
- [C] The tiled prefill path also splits statically (tiled/tiled.cpp:867-868, `g0/g1 = ngroups*ith/nth`).
- [M] The host is an Ultra 9 285HX: CPUs 0-7 are P-cores at 5.5 GHz, 8-23 are E-cores at 4.7 GHz, no SMT (lscpu).
  - The server runs `-t 16`, unpinned (frozen.json; bench `cpu_mask 0x0`, `cpu_strict false`), so about 8 P + 8 E.
  - Host load during the 0522 runs was 2.6-12.6 from Kev, Laya, embeddings and agents.
  - 16 of our threads plus ~10 others on 24 cores means threads get preempted. With static slices, one preempted
    thread stalls the whole op for a time slice.
- [D] The CPU-expert path is slow for its bytes:
  - VTune (b50-opus-s0 0504): ~1.5 s of GPU kernel time over the ~64 timed tokens ≈ 23 ms GPU per token, in an ~86 ms
    token (11.6 t/s, head off). So ≳ 50 ms per token is CPU experts plus hand-offs.
  - 42 layers × 10 experts × 1.67 MB = 0.70 GB per token, an effective ~14 GB/s.
  - Host DRAM measured 60.7 GB/s at 8 threads (WORK-SPLITS.md).
  - The 27B's CPU-resident dense layers ran ~80 GB/s-equivalent at 8 threads (2.55 ms per layer, 042a/b). That path is
    plain MUL_MAT with dynamic chunking, which is what MUL_MAT_ID lacks here.
  - The gate/up experts are grid IQ types (IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S, ITERATIONS 11:35Z), the costliest AVX2
    dots. E-cores (Skymont, 4 × 128-bit SIMD) run them at roughly half P-core speed [E].

**Change**
- Stage 0 (flags only):
  - `-t` {8, 12, 16, 20} × `--cpu-mask` {P-only 0xFF, all} × `--cpu-strict` {0, 1} × `--poll` {50, 100}.
  - `-tb` / `--cpu-mask-batch` separately for the CPU prefill of short prompts (idea 2).
  - All flags exist in common/arg.cpp:1521-1612.
- Stage 1 (code, `GGML_CPU_MMID_DYNAMIC=1`): in `ggml_compute_forward_mul_mat_id`, when nr1 ≤ 4:
  - Flatten (expert, 16-row chunk) over all used experts into one queue.
  - Use one atomic counter (already allocated per expert: `atomic_current_chunk`).
  - Each output row is still one `vec_dot` over the full K, so the output is **bit-identical**.
  - Apply the same rule to the tiled path's static group split.
- Feed the measured per-type CPU cost (ms per expert by quant type) into S1.4's placement policy. Moving to the GPU the
  layers whose types are slowest on the CPU saves more per GiB of VRAM than "the first N layers".

**Expected [E]**
- The CPU-expert part is ≳ 50 % of the pass. Balancing 8P + 8E (≈ 12.8 P-equivalents vs 16 × 0.6 = 9.6 today), plus
  removing preemption stalls, cuts that part by 20-30 %. That is **+5-15 % decode**.
- The @4K ABAB spread should also shrink. The 0522 pairs disagreed (+22.8 / -8.2 %) at loads of 7.9-12.6.

**Effort** XS (stage 0); S (stage 1, ~60 lines).

**Risk**
- Pinning or spinning (`--poll 100`) takes CPU from the live Kev/Laya/embeddings services. Measure their latency (one
  request per second against :11435 and :18040, read-only) during the sweep, and prefer the P-only mask if it is close.
- No quality risk in stage 1.

**Test**
1. CPU-only microbenchmark (an evalq job so host load is recorded):
   - A `test-backend-ops perf -o MUL_MAT_ID -b CPU` case, or a ~60-line bench in tests/, with the Flash-Next shapes:
     n_as 512, n_used 10, (m, k) = (512, 2560) gate/up and (2560, 512) down, types IQ2_XXS / IQ2_XS / IQ3_S / IQ3_XXS /
     IQ4_NL / Q2_0, n = 1, 2, 3.
   - Run at threads {8, 12, 16, 20}, masks P-only/all, static vs dynamic.
   - Gate: dynamic ≤ 0.85x static time at the best thread count, and output bitwise equal to static.
2. Flash-Next ABAB (C1) with the best stage-0 flags vs `-t 16`, then dynamic 0/1:
   - ≥ +5 % @4K and short in both pairs.
   - `ae-quick` identity: greedy text and logprobs bitwise equal for stage 1.

## 4. Deterministic top-k, plus a per-node hash bisect tool

**Evidence [C]**
- Flash-Next is not bit-reproducible across identical launches (top-1 0.989, first-token logprob deltas up to 0.3,
  DEMO-QUALITY.md). The 27B is bit-identical.
- The radix top-k emits winners in atomic arrival order: `top_k_radix_select_f32`, ggml-sycl/topk-radix.cpp:131-145;
  split variant :425-437, which also orders groups by a global atomic.
  - On ties at the pivot it keeps "the first `need` pivot-equal columns" by arrival (`pos < need`). So **which tied
    columns win is nondeterministic**, not only their order.
  - Radix is used for k > 8 (`SYCL_TOP_K_SCAN_MERGE_MAX_K = 8`, ggml-sycl.cpp:3555).
- Flash-Next's QSA indexer calls `ggml_top_k` with `n_top_pool = indexer_top_k/kpool` (qwen4exp.cpp:873-874).
  - Its scores are sums of rectified (≥ 0) head scores, so exact-zero ties are common once `n_pool > n_top_pool`.
  - The picked pools are "live" whenever their score is ≥ 0 (qwen4exp.cpp:923-925).
  - So two launches can attend to **different KV cells** after the first ~`indexer_top_k` tokens.
  - That fits the observations: Flash-Next only (the 27B has no indexer); prefill-first; larger than rounding noise.
- Short prompts are "sometimes" non-identical too, so there is at least one more source. The MoE router uses the ordered
  `ggml_argsort_top_k` (llama-graph.cpp:2410), so it is not this one.
- No float atomics remain in ggml-sycl (only count-equal's int add). The other atomic users are `fused-gemm.cpp:1259`
  (MMID schedule; row order only) and `fattn-sparse.cpp:46`.
  - fattn-sparse compacts KV indices by arrival. It is off today (`GGML_SYCL_SPARSE_FA=0`), but **opus-2 idea 2 would turn
    it on**. Its gather order then sets the online-softmax order, so it needs the same fix first.

**Change**
- (a) In both radix emit loops, replace the per-element `fetch_add` with a work-group exclusive scan over the
  gt/eq flags in column order (`sycl::exclusive_scan_over_group`).
  - Ties then resolve to the lowest column index, and the output is in index order.
  - In the split variant, give each group its base by part index (prefix over per-part counts) instead of a global
    atomic.
  - Same for `fattn-sparse.cpp`'s compaction before sparse FA is enabled.
  - Switch: `GGML_SYCL_TOPK_DETERMINISTIC`, default on after the gate.
- (b) Bisect tool, `tools/node-hash` (Rust driver plus a ~80-line C++ callback):
  - A `cb_eval` callback in the pattern of examples/eval-callback copies each node to the host and writes (name, op,
    xxh64).
  - Run the same prompt in two fresh servers, or twice with `--no-op-offload` / `-t 1` toggles. The first differing node
    names the next source.
  - Hand it to b50-prefetch, whose brief includes finding the nondeterminism by code reading.

**Expected**
- No speed change; the scan costs < 1 µs per row.
- Flash-Next gets bit-identical A/A, so `ae-quick` identity (3 min) replaces the top-1/KL-vs-A/A-floor gate, and every
  later Flash-Next speed change can be proven lossless as on the 27B.

**Effort** S (scan ~40 lines; tool ~150).

**Risk**
- The tie choice changes from arbitrary to lowest index. That is equally valid; the reference marks the order as
  unimportant (the CPU top_k swaps its first two outputs on purpose, ops.cpp:8790).

**Test**
1. test-backend-ops: new TOP_K cases with tie-heavy rows (50 % exact zeros, some -inf; ncols 4096-65536; k 16-2048).
   - Run each 20 times on SYCL0. Require bitwise-equal outputs every time, and equal index sets to the CPU backend when
     the CPU uses the same lowest-index tie rule (add it in the test's comparator).
2. Flash-Next A/A on two fresh launches, prompt > `indexer_top_k` tokens (the 32K needle prompt):
   - Before: differ. After: identical greedy text and logprobs, or the node-hash diff names the remaining op.
   - Smoke ≥ 8/10, needle found.

## 5. Attribute the "cache-unstable" major faults: the PLE n-gram table faults by design

**Evidence**
- [C] `per_layer_token_embd` (27.08 GiB "embed" class, IQ4_NL) is a hashed n-gram table read lazily.
  - `TENSOR_READ_LAZY` at qwen4exp.cpp:216; the mapping uses `POSIX_MADV_RANDOM` (llama-mmap.cpp:756-757).
  - Each token reads `ple_n_heads = (ngram−1) × heads_per_ngram` rows at hash positions spread over 27 GB
    (qwen4exp.cpp:1352-1364). Each row is 90 B (160 values, as in strata's pack), in its own 4 KiB page.
- [D] So every new token costs about `ple_n_heads` major faults in the PLE range whenever the page cache was dropped.
  - The 0522 protocol does "drop + prewarm per run" and never prewarms the PLE (correctly, li73).
  - A run window is ~3 × 3.66K-token prompts plus G2/smoke/decode, ≈ 11-12K tokens.
  - With `ple_n_heads` ≈ 16 (unverified; read it from the GGUF keys) that is ~180K faults. The 0522 windows showed
    150-260K, and so did G0 tries 1-3.
  - The time cost is small: about 16 random 4 KiB reads per token issued together by `llama_prefetch_rows` (WILLNEED),
    ~0.1 ms per step [E].
  - Fable's G0 verdict already flagged this ("if those come from the 29 GB embedding lookup, fewer CPU experts will
    never reach zero").

**Change**
- `cachectl residency`: report pages added per tensor class between the start and end of a run. In the PLE range,
  pages added ≈ faults, because `MADV_RANDOM` means one page per fault.
- `g0_report.py` and the C1 run record: gate on CPU-expert-class faults (or stall time), and print PLE faults
  separately with the expected value `tokens × ple_n_heads`.
- Keep the CACHE-UNSTABLE label only for expert-class faults above a budget.
- Record loadavg per run next to it. Per idea 3, host CPU load is the other likely cause of the @4K swings.

**Expected**
- No speed change. G0 becomes decidable, so S0.4 (lock) and S1.1 (ncm34 decode) get a verdict instead of
  "CACHE-UNSTABLE".
- The 0522 prefill result (+15 %) stands either way.

**Effort** S (cachectl Rust + the report script).

**Risk** None to output. If the expert-class count is still high after the split, that is a real finding for S0.4.

**Test**
1. One 3-run Flash-Next AAA (C1, 50g, prewarm):
   - PLE pages added within ±20 % of `tokens × ple_n_heads`.
   - The sum of class deltas within ±10 % of the measured majflt.
2. A repeat run without a drop in between (same prompts): PLE faults fall to near zero, and the speed stays within the
   gate. That separates the n-gram faults from expert eviction.

---

## Order I suggest
1. Idea 5 and idea 2 stage 0 first: one evalq job each, no rebuild. They fix the measurement and give a TTFT win.
2. Idea 3 stage 0, plus its CPU microbenchmark: also tells S1.4 which layers to move.
3. Idea 4: makes every later Flash-Next change provable as lossless.
4. Idea 1: the biggest gain (prefill and long-prompt TTFT) and the most code. Its microbenchmark can run in parallel
   with 2-3.

## Considered, not proposed
- **Integrated GPU for the CPU experts** (UMA, no PCIe): no iGPU is exposed. `/dev/dri` has only the two B50s
  (renderD128/129, 04:00.0 / 08:00.0), and enabling one is a BIOS/host change.
- **GPU expert LRU with miss uploads** (#27861 / Unsloth moe-cache): rejected by measurement (measured.md:64, 102, 119).
  Idea 1's pinned ring is the part of it that would have helped.
- **PLE rows prefetched one step early from the MTP draft tokens:** ~0.1 ms per step at most. Not worth it.
- **Merging gate+up CPU expert MUL_MAT_IDs:** ~20 µs per layer of barrier and quantise savings, ~1 %. research-1 #6
  covers the GPU-side fused gate+up.
- **Lower `--cache-ram` for Flash-Next:** already 2048 in frozen.json (the 8 GiB default explained the G0 growth).
