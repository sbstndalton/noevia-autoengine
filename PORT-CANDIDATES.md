# B50 engine: code worth porting (MoE decode and speculative decoding)

Date: 2026-11-12. Author: b50-haiku-ports (Haiku research worker, read-only).
Scope: the owner's engine (`~/noevia-work/autoengine/`, llama.cpp/SYCL on 2x Arc Pro B50, Rust host glue).
Method: local reads of `DESIGN.md`, `ITERATIONS.md`, `REPORT.md`, `research/*.md` and the forks under `engine/`, then
read-only GitHub queries (`gh api`, `gh pr view`, code search). Nothing was built, run, or benchmarked, and no models
were touched.

Evidence labels: **measured** = a number in the upstream PR or repo text (hardware given; not reproduced here);
**unmeasured** = plausible from code reading only.
Licences are from each repo's root LICENSE, or the SPDX header on the file. AGPL and GPL are ideas only.

## 0. Already in our fork: verify, do not port

| item | where in our fork | upstream evidence | what to check on B50 |
|---|---|---|---|
| Fused MoE mul_mat_vec_q for TG (llama.cpp #21920, merged 2026-04-23) | `engine/inferssd/engine/ggml/src/ggml-sycl/ggml-sycl.cpp:3820` `ggml_sycl_mul_mat_id_mmvq_fused`, called at :3880 | measured: B70 TG 33.3 → 46.0 t/s (+38 %), Qwen3.5-35B-A3B Q4_K_M, d=16k | The function name matches #21920. Confirm it fires for our MoE models (it needs ne12 == 1 and FP32 src1), and that the fork matches upstream. This is probably the largest decode gain already in the code, if the gate fires. |
| Q6_K MoE reorder (llama.cpp #24452, merged 2026-06-16) | `ggml-sycl.cpp:3539` `reorder_qw_q6_k`, dispatch at :3606 | measured: B70 decode Q5_K_M 81.7 → 85.8 (+5 %), Q4_K_M 85.7 → 91.0 (+6 %) | The kernel exists. Check that the MoE `mul_mat_id` reorder gate covers Q6_K experts. If it does not, the gate change is about 10 lines (S). |
| ngram lookup (`common/ngram-map.cpp`, `ngram-cache.cpp`, `ngram-mod.cpp`) | `engine/inferssd/engine/common/` | none measured here | Present. See candidate 7 for upstream fixes to check. |

Why the SYCL MoE path still has host waits: `ggml-sycl.cpp:4594-4600` says `ggml_sycl_mul_mat_id()` does a blocking host
wait after a memcpy, and that this disables SYCL graphs for `GGML_OP_MUL_MAT_ID`. This is the same family of stalls as
the card-switch sync in ITERATIONS.md (004c). Candidate 5 is the upstream fix for it.

## 1. Table (ranked by expected decode gain divided by effort; MoE and speculative first)

| rank | candidate | source (pin) | licence | lang | what it does | why it should help on B50/SYCL | effort | evidence | status in our fork |
|---|---|---|---|---|---|---|---|---|---|
| **1** | Trimmed MTP draft output head (llama.cpp PR #31037, open) | ggml-org/llama.cpp PR 31037 (`src/llama-model.cpp`, `src/models/qwen35.cpp`) | MIT | C++ | Drafts from the first K rows of the output head (98304 rows, lowest token IDs). The target head is unchanged, so output is unchanged. | Shrinks the draft-step head matmul, which is large for a 248k vocab. Spec decode is a priority. | **S** (~107 lines). Port to qwen35moe. | measured (SYCL, graphs off): 93.3 → 100.2 t/s (+7 %), drafted/accepted identical (789/687). **Graphs on crashed 3/3 runs, with or without the trim.** | absent |
| 2 | Wide mat-vec for multi-token verify windows (llama.cpp PR #31528, **closed, not merged**) | PR 31528 (`ggml-sycl/mmvq.cpp`, `vecdotq.hpp`, `dequantize.hpp`) | MIT | C++ | Reorder-layout mat-vec kernels for q4_K/q5_K/q6_K at n = 2..8 (multi-column). n = 1 is unchanged. | A spec verify step is an n = T batch. Its cost sets the speed-up ceiling of spec decode. | **M** (1147 lines, templated). | measured (SYCL, k = 4096 test-backend-ops): n = 2 1.58×, n = 4 1.26×, n = 8 1.91× (m = 4096); up to 2.12× at m = 6272. n = 1 unchanged. | absent. **Read why it was closed before porting.** Possibly superseded. |
| 3 | Adaptive MTP draft depth (`--spec-type draft-mtp-adaptive`, PR #27210, open) | PR 27210 (`common/speculative-adaptive.h`, `speculative.cpp`) | MIT | C++ | Counting state machine: climbs the depth after N clean verifies, drops it when drop-pressure builds. | Our MTP acceptance was 63–89 % (Strata path, notes). A fixed depth of 3 wastes verify work when acceptance is low. Pure policy, so cheap to port into the Rust host glue. | **S–M** (521 lines across `common/`; the state machine is in `speculative-adaptive.h`). | unmeasured on B50. PR says depth ≥ 7 is needed for the benefit and that it can hurt older hardware. | absent |
| 4 | KV-only MTP catch-up graph (PR #31750, open) | PR 31750 (`src/llama-graph.cpp`, `models/qwen35.cpp`, `qwen35moe.cpp`, `qwen3next.cpp`) | MIT | C++ | When catch-up needs no logits or embeddings, the graph computes only K/V (no attention, FFN or head). | Less work per spec step in the catch-up phase, which matters for our MoE family. | **S–M** (162 lines). | measured on W7800/RADV (Vulkan, not SYCL): decode time per spec step −2.2 %, prompt −3.7 % at 131k. | absent |
| 5 | Device-side MoE scheduler + grouped XMX MoE GEMM (PRs #29245 and #30156, both merged: 2026-10-08 and 2026-11-10) | ggml-org/llama.cpp: `ggml-sycl/fused-gemm.{cpp,hpp}` (new), `common.hpp`, `mmvq.cpp`, `ggml-sycl.cpp` | MIT | C++/SYCL | Builds the MoE expert schedule on the GPU (no host round-trip). Runs grouped expert GEMMs on XMX `joint_matrix`. Keeps the graph unbroken and lifts the multi-GPU graph restriction. | Removes the blocking host wait that disables graphs for `MUL_MAT_ID` (fork `ggml-sycl.cpp:4594`). This also targets the per-switch sync. Our fork has no `fused-gemm.cpp`. | **M–L** (≈645 + 1358 lines, dependent on #29245). | measured: prefill (TTFT) on B60, 1 GPU, 128-token prompt: PP 312.7 → 738.1 t/s; 2048 tokens: PP 1244 → 1530 (+23 %). **Decode without graphs is flat to slightly worse** (TG −4.6 % at 128 tokens, −0.15 % at 2048). Decode gain from graph replay is unmeasured. | absent |

Candidates reviewed and left out, with the reason:

| item | reason |
|---|---|
| llama.cpp #32058 `comm_exchange_fast` (open, 2026-11-11) | Measured +6–7 % TG, but only for `-sm tensor` (tensor split, allreduce). Our layer split does not use that path. Revisit only if we move to tensor split. |
| llama.cpp #31415 MTP graph reallocation fix, #31278 unloaded MTP layers in placement counts, #31610 `--fit` for draft models | Bug fixes in the MTP path. Check them when the trimmed head (rank 1) is ported, because they touch the same code. Not performance candidates on their own. |
| ktransformers `kt-kernel/operators/sycl/gptq_int4_xmx-*.hpp` (Apache-2.0 per SPDX and root LICENSE; merged PR #2250 on 2026-10-19; latest main 1833914c9) | Real XMX MoE code: `gptq_int4_xmx-fused-expert.hpp` fuses gate/up → SwiGLU → Q8 → down in one work-group with SLM (decode), and `xmx-prefill.hpp` does row-batched prefill. **Not a direct port:** (a) the fused decode kernel hard-codes H=2048, I=512, group=128 (its Panther Lake profile); (b) it is GPTQ-INT4 (symmetric), not GGUF, so it needs a repack; (c) the only published numbers are images (Core Ultra 7 356H iGPU and RTX 5060 laptop), not B50; (d) the bench is Python/torch. **Use as an idea reference** for a GGUF-native fused expert kernel, effort L. Logged here as a larger candidate, not in the top five. |
| XeStrata (LGPL-3) and its XMX expert GEMM | Already decided (`research/xestrata.md`). XMX expert GEMM is 11–15 % slower than dequant + oneMKL on BMG per XeStrata's own INTEL.md. Do not port. |
| Python-first engines: vLLM, SGLang (Apache-2.0) | Not in the hot path (rule). Their spec-decode proposers (EAGLE / MTP / ngram) are algorithm references only. vllm-xpu-kernels is already in `vendor/`. |
| mistral.rs (MIT, Rust, master pushed 2026-11-09) | No SYCL backend (CUDA / Metal / CPU). `speculative/builtin_mtp.rs` (21 KB) is an EAGLE-style MTP proposer that refreshes the drafter over accepted rows, using paged KV. Useful as a **design reference** for MTP state after rejection. Our Strata path already does this with rollback. Idea only, effort L. |
| candle (Apache-2.0, Rust, main pushed 2026-11-10) | No SYCL. `quantized/fast_mmvq.rs`, `repack_x86.rs`, `k_quants.rs`, `avx.rs`, `neon.rs` are CPU k-quant dot products. **Only relevant if the CPU expert sink becomes the bottleneck** (the InferSSD path). Effort M. Unmeasured. |
| ngram safety and quality fixes (candidate 7 below) | Listed separately because they are correctness work, not speed. |

Candidate 7 (small, do first if the fork is affected): ngram cache fixes. **#31161** (open, "fix ngram cache draft out of
bounds read", issue #30724): a `size_t` wrap when the input is shorter than the n-gram size gives a heap buffer overflow,
found by ASan. Our `common/ngram-cache.cpp:56` uses the same index shape, `draft[1 + i - inp.size()]`, so **check the guard in
our copy before anything else** (S). Also **#27866** (open, reset ngram-cache state between requests; state leaks across
requests otherwise) and **#29548** (open, ngram-simple gives up on periodic text). Gain from lookup decoding depends on the
workload (repetitive text or code), and nothing is measured here.

## 2. Top 5 (ports, not verifies)

**Top pick: rank 1, trimmed MTP draft head (#31037).** It is the best gain-per-effort among ports. It is about 107 lines, it
was measured on SYCL (+7 %, drafted and accepted counts unchanged), and it is draft-only, so the target output is unchanged.
It touches the MTP path, which is the owner's speculative priority. The caveat is that the same PR measured **SYCL graphs
crashing 3 of 3 runs with or without the trim**, so it must ship with graphs off for MTP. The fork already disables graphs
for `MUL_MAT_ID`, which limits the exposure for MoE models, but not for dense hybrid models. Port target: `qwen35moe` first
(our MoE family), then check that the head shape matches our Qwen3.6-35B-A3B. Verify on B50 with the ITERATIONS protocol
(prompt and decode t/s, G2 top-k agreement, 10-item smoke) before and after. Keep the 98304-row figure as a parameter, not a
constant.

**2. Wide mat-vec for verify windows (#31528, closed).** The reported n = 2..8 speed-ups (1.2–2.1×) are the most
direct lever on speculative throughput, because a spec verify step is an n = T batch and its cost sets the ceiling.
It is not a MoE kernel: it covers dense q4_K/q5_K/q6_K mat-vec. For MoE, verify touches T × k experts, so the gain is
smaller unless the expert path reuses it. **Before porting, read the closing comment.** If maintainers closed it in favour
of a successor, port the successor instead. Effort M (1147 lines, mostly templated), and the B50 tuning caveat in
DESIGN.md applies (decode is bandwidth-bound on G21, so re-sweep the column-per-subgroup split).

**3. Adaptive MTP draft depth (#27210, open).** This is a control-policy change and cheap to port, in the Rust host glue or
`common/speculative.cpp`. It helps most when acceptance is high (our notes show 63–89 %), and it hurts on hardware that cannot
run deep drafts fast. The PR says it needs a depth of about 7 or more. On B50, the current cap of 3 drafts means the
benefit is probably small. Port only after a measured sweep of acceptance versus depth on the owner's benchmark set
(`bench/set.json`).

**4. KV-only MTP catch-up graph (#31750, open).** It removes work from the catch-up step of each spec round, mainly for
Qwen3.5/3.6 MoE. The measured gain (−2.2 % decode step, −3.7 % prompt) was on Vulkan, not SYCL, so expect less here. Effort
S–M (162 lines). Its test (`test-llama-archs`, checks K/V equality for F16 and Q8_0) is worth porting even if the speed-up
is small, because it guards the same state as our Strata rollback.

**5. Device-side MoE scheduler + grouped XMX GEMM (#29245 + #30156).** This is the upstream answer to the host-wait problem
in the fork (`ggml-sycl.cpp:4594`), and it is the only candidate here that targets the per-switch sync seen in
ITERATIONS.md (004c). Its measured prefill gain is large (TTFT halved on one B60 at 128 tokens, +23 % PP at 2048), and it
lifts the multi-GPU graph restriction. Decode is the caveat: without graphs, TG is flat to −4.6 % on B60, so the decode
benefit depends on graph replay working on SYCL for `MUL_MAT_ID`, which is untested. The effort is M–L: a 645-line
scheduler plus a 1358-line grouped GEMM that depends on #29245. The grouped XMX GEMM also needs the joint_matrix path, and
our notes say XMX expert GEMM can be slower on BMG (XeStrata: 11–15 %), so measure both variants. Verify on B50 with graphs
on and off, plus the card-switch counter (004c method) to see whether the wait count drops.

## 3. Method notes and limits

- No builds, runs or benchmarks. Every performance number above is from the upstream PR or repo text, on the hardware
  named there, and needs reproducing on B50.
- Upstream PR bodies and numbers were read through `gh`; the GitHub rate limit was 4906 remaining at the time of the
  query. The ktransformers SYCL numbers are only in images.
- Pins: llama.cpp master as of the query (PRs as listed); ktransformers main 1833914c9; mistral.rs master; candle main.
  Our fork base is the one in `engine/inferssd/engine/` (not pinned in this file; the upstream diff for
  #21920 and #24452 was judged to match by function name, and should be confirmed by diff).
- Licence: MIT for llama.cpp, mistral.rs; Apache-2.0 for ktransformers, candle, vLLM, SGLang. Any port keeps the upstream
  copyright and licence header. No AGPL or GPL source is recommended for copying.
- Not checked: whether the fork's ngram cache has the #31161 guard (the shape matches, so check first); the closing reason
  for #31528; the graph behaviour of #30156 on SYCL for `MUL_MAT_ID`.

## li58: ports from other engines (2026-11-13)

Read-only research. Licences and file paths were read with `gh api` today (13 Nov 2026). Everything marked
"(upstream)" is a statement from repo/file contents; every gain figure is MY ESTIMATE from the arithmetic shown, not
measured on B50. Gain is for our two Phase 1 models: 27B dense (22.4 t/s, 87 % of a step in allreduce host round
trip) and Flash-Next MoE (17.4 t/s short, CPU experts, MTP head gives ~0).

Licences found: vLLM, SGLang, ktransformers, IPEX-LLM, vllm-xpu-kernels, torch-xpu-ops, IPEX, openvino.genai, LMCache,
Mooncake, Medusa, LookaheadDecoding, fiddler, EAGLE, TensorRT-LLM (LICENSE text says Apache-2.0; GitHub API says
NOASSERTION), oneCCL (LICENSE text: Apache-2.0 for oneCCL itself; third-party parts separate) are all Apache-2.0.
PowerInfer is MIT. Nothing below is GPL/AGPL, so all are portable with headers kept; the limit is hardware (CUDA-only
= idea only), not licence.

### 1. Multi-GPU comms without host round trips (27B)

Estimate frame: 64 layers x 2 allreduces = ~128 per step, each ~3 rows x 5120 x 2 B = ~30 KB (latency-bound, not
bandwidth-bound; the x4 link at 6.9 GB/s moves 30 KB in ~4 us). So the cost is the host sync, not bytes. If the
comm share goes 87 % -> 25 % of the step: 1/(0.13+0.25) = 2.6x upper bound, ~45-55 t/s after losses. Overlaps with
b50-link's ring; below is what to borrow, not to duplicate.

1a. vLLM `csrc/custom_all_reduce.cuh` (+ `csrc/custom_all_reduce.cu`, Python side
    `vllm/distributed/device_communicators/custom_all_reduce.py`). Apache-2.0. Idea: peer-mapped IPC buffers
    (`cudaIpcOpenMemHandle`), one-stage kernel for small messages (upstream picks by size and world size, e.g.
    world<=4 and <512 KB), two-stage reduce-scatter+gather for larger; signals are flags in IPC memory so no CPU
    is in the loop and the whole thing is graph-capturable. CUDA-only code: IDEA ONLY for the kernel, but the
    structure (flag-based barrier in shared memory, one-shot because our payload is tiny) is exactly what a SYCL
    kernel needs. Port cost M (rewrite as a SYCL kernel, depends on P2P working). First measure: ae-quick
    `zeDeviceCanAccessPeer` + a 30 KB ping-pong over an IPC-mapped buffer between GPU0 and GPU1, us per round trip
    versus the current host path. If the answer is "no peer access", 1a/1b fall back to 1c.

1b. vLLM `vllm/distributed/device_communicators/xpu_communicator.py`, `all_reduce` calls
    `dist.all_reduce` (upstream, line 75), i.e. oneCCL via torch. So vLLM XPU has no own custom kernel: it relies on
    oneCCL. Port value is the oneCCL path: `uxlfoundation/oneCCL` (Apache-2.0) with SYCL backend; ccl "scale-up"
    uses Level Zero IPC over PCIe/Xe Link where the driver allows it. Pure C++ library, runs on Arc in principle
    (support on B50 not verified). Port cost S-M: link libccl, call `ccl::allreduce` on a SYCL queue from the
    ggml-sycl split path, replacing the host memcpy. Risk: oneCCL has CPU-proxy progress threads for non-NVLink-like
    fabrics, so it may still hop through host and be no faster than ours. First measure: standalone oneCCL
    `allreduce` benchmark (oneCCL `examples/benchmark`) at 30 KB x 2 ranks, latency in us; compare to our measured
    per-allreduce cost (step x 0.87 / 128).

1c. Level Zero IPC handles directly (`zeMemGetIpcHandle` / `zeMemOpenIpcHandle`, Level Zero spec, MIT). Within one
    process two devices can share allocations only if `zeDeviceCanAccessPeer` is true; otherwise the fabric is the
    host. Gain only if P2P exists on this board pair (B50s on separate root ports x8 / x4 may route via CPU root
    complex, which works but is not guaranteed). Port cost M. This is the prerequisite measurement for all of
    area 1; it is the same measurement as 1a.

Not worth porting: SGLang `python/sglang/srt/distributed/device_communicators/` (vLLM's fork, same CUDA design) and
TensorRT-LLM `cpp/tensorrt_llm/kernels/communicationKernels/` allreduce fusion (NVLink/NVSwitch multicast; no XPU
equivalent). Ideas only: fuse allreduce with residual-add + RMSNorm (TRT-LLM "allreduce fusion") to cut one more
launch per layer, ~+3-5 % (my estimate).

### 2. CPU/GPU MoE hybrid (Flash-Next)

Frame: CPU experts cost scales with distinct experts touched per verify row, so a 3-row verify costs ~3x CPU expert
reads (no sharing) = the reason MTP gives ~0. If rows overlap in expert choice (typical overlap of top-10 of 512 is
low, ~2-10 % for random tokens, higher for repetitive text, my estimate), batching saves little by overlap alone; the
real win is reading each unique expert weight once per verify batch (memory-bound: 3 rows share one DRAM pass if the
same expert is hit) and keeping the matrix-matrix kernel instead of 3 GEMVs.

2a. ktransformers `kt-kernel/operators/{amx,avx2,llamafile,moe_kernel}` (Apache-2.0, main pushed today). CPU MoE
    kernels with expert-parallel threads over many tokens per call; and notably `kt-kernel/operators/sycl/`
    (`gptq_int4_xmx-moe.hpp`, `gptq_int4_xmx-fused-expert.hpp`, `gptq_int4_xmx-prefill.hpp`, `gptq_int4_vector-kernels.hpp`;
    upstream, Intel XMX) which is a SYCL-on-Arc MoE hybrid for GPTQ-int4. Already catalogued in section 1 of this file;
    reusing here for the batching question. The AVX512/AMX kernels need a CPU check (our host ISA not recorded here:
    `lscpu` flags is the first thing to look at). Port cost L for the kernels; S to read how they batch tokens per
    expert (group tokens by expert, one GEMM per expert) and apply the same grouping to ggml `MUL_MAT_ID` on CPU.
    First measure: perf of `ggml_mul_mat_id` on CPU with n_tokens 1,2,3 for a 512-expert IQ3_XXS layer. If time
    ~linear in tokens the grouping is missing; if sub-linear nothing to gain.

2b. fiddler (efeslab/fiddler, `src/`, Apache-2.0): same idea in simple PyTorch, decides per-layer whether to ship the
    activation to CPU experts or ship weights to GPU. Idea only. Relevant rule: ship activations (tiny) not weights;
    we already do. Cost S, gain ~0 for us.

2c. PowerInfer (MIT; `smallthinker/` subdir has the MoE-offload + sparse-FFN code, a llama.cpp fork). Closest in code
    shape to ours (ggml-based): look at its expert-cache/prefetch ("ahead-of-time expert prefetch to overlap IO with
    compute") rather than the CPU kernels. Gain for us: expert placement by hotness, e.g. keep the hottest ~N experts
    of each layer on GPU instead of the first-by-layer split of `--n-cpu-moe`. Arithmetic: if routing is skewed so that
    top 20 % of experts take 60 % of tokens (typical MoE skew, my estimate, needs a routing histogram), moving
    them to the spare GPU memory removes ~60 % of CPU expert reads of the offloaded layers: 17.4 -> ~25-30 t/s.
    Port cost M (per-expert, not per-layer, tensor placement in ggml `MUL_MAT_ID` is non-trivial: needs a
    two-stage split). First measure: log expert ids per layer on 200 tokens of QA prompts (a counter in
    topk-moe) and print the cumulative mass of the top 10/20/50 % of experts.

### 3. Speculative variants for a CPU-expert MoE

Already in our fork (checked in `engine/llama/common/speculative.cpp`): draft-simple, draft-eagle3, draft-mtp,
draft-dflash, draft-dspark, ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache. So prompt-lookup/n-gram
and EAGLE-3 are NOT port candidates, only to be tried. No tree verification, no suffix automaton, no lookahead/Jacobi.

Key point: on CPU-expert path verify cost is ~linear in rows, so any speculative method pays only if acceptance is high
enough that (rows x per-row cost) < accepted tokens x baseline. With draft n=2 the break-even acceptance is >=2 of 2
(rows = 3, tokens out = 1 + accepted). Cheapest drafters (n-gram, no head) only fire on repetitive text, where
acceptance is high.

3a. SuffixDecoding (Snowflake ArcticInference; repo name not resolved by `gh` so not fetched; paper and vLLM
    integration exist, licence of the vLLM v1 spec_decode `suffix` method is in vLLM, Apache-2.0). Suffix tree over
    the prompt + past outputs, variable draft length by confidence. Pure CPU C++-able logic, no GPU. Gain: for
    agentic/RAG/code repeats upstream reports large speedups (upstream number not verified by me). For us: draft of
    up to 8-16 tokens for free; verification of k rows still costs k x CPU experts on Flash-Next, so only the 27B
    benefits; arithmetic for 27B: verify batch of 6 costs ~1 allreduce set, acceptance 3 -> ~4 tokens/step vs 3 with MTP n=2,
    +30 % on repeats (my estimate). Port cost M (suffix tree, ~500 lines). First measure: ae-quick with
    `--spec-type ngram-mod` and `ngram-cache` on a repetitive coding prompt, record acceptance; this bounds what suffix
    decoding could add.

3b. Medusa / lookahead (Apache-2.0: `FasterDecoding/Medusa`, `hao-ai-lab/LookaheadDecoding/lade/decoding.py`). Medusa needs
    trained heads; none for Qwen3.8; Lookahead is parallel Jacobi, needs n-gram pool + extra FLOPs per step (cost ~W x N
    rows), which loses on the CPU-expert path. Ideas only; not recommended.

3c. Tree verification (EAGLE-3 / SpecInfer / vLLM `vllm/v1/spec_decode`: tree attention masks). Needs `llama_decode` with
    a tree mask; on 27B with DeltaNet layers, tree masks do not apply to the recurrent state (needs per-branch state copy
    or sequential per-branch), so large port cost L. Idea only.

For Flash-Next, the winning speculative change is not a new drafter but making the verify rows share the CPU expert
pass: see 2a.

### 4. Paged KV + prefix cache

Measured here: repeat TTFT 8.5 s -> 0.24 s; 31K prefix restore 1.9 s vs 67.7 s cold. That covers exact-prefix repeats.
What the others add:

4a. SGLang RadixAttention (`python/sglang/srt/mem_cache/radix_cache.py`, Apache-2.0): a radix tree of cached prefixes, so
    ANY shared prefix (not only whole-slot saves) is reused: shared system prompt + different tails. llama.cpp's
    `--cache-ram` already does LCP matching per prompt cache, so the delta is small (partial prefix across many
    stored prompts, eviction by LRU on tree leaves). Gain for us: small unless many distinct tails. Port cost M. Not
    recommended now.

4b. LMCache (`lmcache/v1/`, Apache-2.0) + Mooncake store (`mooncake-store/`, Apache-2.0): tiered KV (GPU -> CPU RAM ->
    disk/RDMA) with chunk hashing (256 tokens). Our slot save/restore to disk at 31K = 1.9 s is already tiered. Chunk
    hashing would allow reuse of the middle of documents (CacheBlend in LMCache is approximate and changes outputs, so
    not exact). Idea only; port cost L; gain only for multi-node.

4c. vLLM paged attention: block tables; helps for many concurrent sessions of different lengths (fragmentation).
    With 2-3 sessions on 61 GB RAM it is no gain. Skip.

Honest result: area 4 has no clear win above the existing cache; the open question is only memory pressure at
>3 concurrent long sessions, which was not measured.

### 5. Intel XPU kernels (replace a ggml-sycl op)

Our `ggml-sycl` already has esimd.hpp, fattn-dpas, fattn-onednn, fused-gemm-esimd, gated_delta_net, ssm_*, topk-moe,
so much of the IPEX-LLM idea set is already in. Check what's missing.

5a. vllm-xpu-kernels `csrc/xpu/gdn_attn/` (Apache-2.0, pushed today, upstream: SYCL C++ with XMX/ESIMD, no Python
    needed for the kernel itself). Gated DeltaNet attention for Qwen3-Next-style hybrids: candidate for ggml op
    `GGML_OP_GATED_DELTA_NET` and a fused conv1d+gate. Our `gated_delta_net.cpp` exists; value is only if the DeltaNet part
    shows in the profile of the 27B (48 of 64 layers? depends on model; not measured). Port cost M. First measure:
    per-op time breakdown from `GGML_SYCL_PROFILE`-style timing for gated_delta_net versus mul_mat at 1 and 3 rows.

5b. vllm-xpu-kernels `csrc/xpu/grouped_gemm/` and `csrc/moe/` (`moe_align_sum_kernels.cpp`, `moe_gather.cpp`, `topk.cpp`,
    `remap_hidden_states.cpp`; Apache-2.0): grouped GEMM for MoE on XMX. Target ggml op: `GGML_OP_MUL_MAT_ID`
    (ggml-sycl mmid path). Gain for Flash-Next only if the experts move to GPU; with `--n-cpu-moe 42` only 6 of 48 layers'
    experts are on GPU, so gain ~ (6/48 x share of time) = small, ~5 % (my estimate). Becomes important if 2c puts hot
    experts on GPU. Port cost M-L.

5c. IPEX-LLM `python/llm/src/ipex_llm/` (Apache-2.0, REPO ARCHIVED, last push 2026-01-28): low-bit GEMV (`xe_linear`) kernels live
    in a closed/binary `xe_linear` extension, not in the repo source (upstream: `xpu_ops.py` calls compiled ops), so
    there is little C++ to port; skip. torch-xpu-ops / IPEX (Apache-2.0) are PyTorch operators over oneDNN/sycl-tla;
    their GEMM/attention reduce to oneDNN or sycl-tla calls we already use (`fattn-onednn.cpp`). OpenVINO GenAI
    (Apache-2.0): its SDPA/PagedAttention GPU kernels are OpenCL C in the OpenVINO plugin, not SYCL; not drop-in.

### Ranking (expected gain on both models / cost; estimates, not measured)

| # | Candidate | Model | Est. gain | Cost | Score |
|---|-----------|-------|-----------|------|-------|
| 1 | Peer-access / IPC probe (1c) then one-shot flag allreduce (1a) | 27B | up to 2.6x, say +80 % | M | high, and the probe is S |
| 2 | Expert-hotness histogram, then hot experts on GPU (2c) | Flash | +40-70 % if skew holds | M | high; histogram is S |
| 3 | CPU `MUL_MAT_ID` token grouping check (2a) | Flash | makes MTP pay: 17.4 -> maybe 25 | S-M | high |
| 4 | oneCCL standalone latency benchmark (1b) | 27B | unknown, may equal ours | S | medium |
| 5 | ngram-mod / ngram-cache measurement, then SuffixDecoding (3a) | both on repeats | +30 % repeats only | S then M | medium |
| 6 | Allreduce + residual + norm fusion (1 note) | 27B | +3-5 % | M | low |
| 7 | gdn_attn from vllm-xpu-kernels (5a) | 27B | unknown | M | low until profiled |
| 8 | Radix tree, LMCache, paged KV (4) | neither | ~0 | M-L | skip |

Overlap warning: items 1/4/6 belong in b50-link's lane; send them the probe design rather than building in parallel.
Not verified: B50 peer access; oneCCL working on B50; our CPU ISA flags; SuffixDecoding's repo and upstream numbers;
that our fork matches the llama.cpp master (files read from `engine/llama` only).
