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
## li58 multi-GPU comms without host round-trips + Intel XPU kernels (b50-haiku-comms, 2026-11-13)

Scope: part A of li58. Read-only. Nothing built, run or benchmarked; no GPU, no models. Rows 1-9 are comms; 10-11 are XPU decode kernels. Rows 1 and 2 attack the measured ~72 ms/pass host wait in `ggml_sycl_comm_exchange` without needing P2P. Row 9 is the gate for every IPC-based design, so it goes first.

Evidence labels: **measured** = a number in the source's own text (hardware not ours); **unmeasured** = read from code, not run. Licences from each repo's LICENSE or the file's SPDX header. Pins are shallow clones in `~/noevia-work/research-src/` (source only, not built). TRT-LLM was read via `gh api` at HEAD on 2026-11-13, with no pin. Re-pin before porting.

Pins: llama.cpp ref `autoengine/vendor/ref/llama.cpp` @21f2f9a1 (2026-11-11); vLLM @7dadcb64 (2026-11-13); SGLang @084a5e9a (2026-11-13); oneCCL @51ce6398 (2026-11-03); NCCL @ad2d192c (2026-11-09); momoe vendor (commit dated 2026-11-11). Our fork: `engine/llama-unsloth/ggml/src/ggml-sycl/ggml-sycl.cpp:7925-7942` (exchange: `q0->wait()`, `e0.wait()`).

| rank | candidate | source (pin, file:line) | licence | lang | what it does | why it should help on B50/SYCL | effort | evidence | status in our fork |
|---|---|---|---|---|---|---|---|---|---|
| 1 | llama.cpp CUDA `allreduce.cu`: per-call arrival token in pinned mapped memory, plus a copy-engine path with cross-stream events | llama.cpp @21f2f9a1 `ggml/src/ggml-cuda/allreduce.cu:43-66` (token flag: volatile store + `__threadfence_system`, no reset), `:82-200` (3-phase chunked kernel, 8 blocks with per-block tokens), `:240-257` (1 MB chunked path, copy path ≥1 MB, 32 MB cap), `:364` (2-slot ring) | MIT | CUDA C++ | 2-GPU allreduce with no P2P. Each GPU writes its half to `cudaHostAllocMapped` memory, publishes a strictly increasing token, and spins on the peer's token. Big tensors go D2H/H2D through the copy engine with events, so nothing spins. | Same lever as the 72 ms/pass host wait (fork `ggml-sycl.cpp:7929,7942`: two queue drains, two `.wait()`s, four copies). It is an in-tree MIT reference for the exact problem: no P2P, pinned host memory. Port the chunked kernel to SYCL, using system-scope atomics (`sys_atomic_u32`) not volatile (STRATA §2b). This is the concrete template for STRATA §5 #1. | M (~400 lines CUDA to SYCL, plus ggml glue) | unmeasured on B50; file has no benchmark numbers | absent. Start here. |
| 2 | oneCCL `Rt64_128_PCIE`: 128-byte messages, flag in the 16th lane, ring over host buffers (Intel's own no-P2P ring) | oneCCL @51ce6398 `deps/libccl/src/coll/algorithms/utils/protocol/proto_rt64_128.hpp:26-100` (payload 15/16 of lanes; flag inserted `:136-195`; `:37` "128-byte transaction is not atomic across HBM channel"), `allreduce/sycl/allreduce_pcie.hpp:73,145` (`p2p` flag, host ring), `reduce_scatter/sycl/reduce_scatter_pcie.hpp:142` | Apache-2.0 | SYCL/ESIMD (inline asm) | Ring messages over host-visible buffers. Each message carries its own flag in the same transaction, and the receiver polls the flag. Works with `p2p` off. | Built by Intel for PCIe cards without P2P, over the same memory type we have (pinned host). The per-message flag removes the separate fence and flag write. The `:37` note means the flag must sit in the same transaction as its payload, so do not split them. | M-L (ESIMD asm; needs the ESIMD build path on the B50 toolchain) | unmeasured here (oneCCL benchmark numbers not read) | absent |
| 3 | NCCL LL protocol: 16-byte lines of (data, flag) pairs, one `st.volatile.v4` per line; reader spins per line | NCCL @ad2d192c `src/device/prims_ll.h:104-139` (load-and-check loop), `:148-150` (`storeLL`, one 16-byte store with flag) | Apache-2.0 (file SPDX; repo mostly Apache-2.0) | CUDA C++ | Every 8 bytes of payload carry a 4-byte flag, so the reader needs no fence and no separate flag. LL128 is the 128-byte variant (`prims_ll128.h`). | Our 134 allreduces per pass each cost ~0.56 ms (STRATA §2c), so the flag round trip matters at this size. The inline flag removes one sync per line; the cost is 50% of wire bytes. Needs 16-byte stores to be atomic on Xe2, which is unverified. | M | unmeasured on B50 (NCCL numbers are for NVLink/IB) | absent. Design reference. |
| 4 | TRT-LLM Lamport one-shot: element sentinel (`-0.0`) instead of a flag, with dirty buffers cleared off the critical path | TRT-LLM HEAD via `gh api` (2026-11-13), `cpp/tensorrt_llm/common/lamportUtils.cuh:67` (sentinel `-0.0`), `:100-121` (init value), `:125-165` (volatile 16-byte load; dirty test on raw bits), `:231-252` (`clearDirtyLamportBuf`), `:276-315` (`waitAndUpdate`) | Apache-2.0 (file header) | CUDA C++ | One-shot allreduce: each rank writes its partial into the peer-visible buffer. The reader polls each packed vector until it is not the sentinel. Buffers are reset in rotation, so the next call starts clean. | Gets rid of the flag and the per-call sync, with the same aim as row 1 but a different protocol. Works on mapped host memory if the check is per 16-byte packed vector. The sentinel test must be bitwise (`:164`), because typed float compares can flush nearby patterns. | M | unmeasured on B50 | absent. Pick one of rows 1, 3, 4 to build. Do not build two. |
| 5 | vLLM `custom_all_reduce`: 1-stage and 2-stage (reduce-scatter then all-gather), monotonic start/end flags per (block, rank) | vLLM @7dadcb64 `csrc/custom_all_reduce.cuh:8-29` (1-stage), `:31-` (2-stage), `csrc/custom_collective_common.cuh:58-62` (`Signal`), `:203-217` (volatile `barrier_at_start`), `:249-265` (system-scope atomic barrier); `vllm/distributed/device_communicators/custom_all_reduce.py:120-138` (size caps; 8 MB at 2 GPUs) | Apache-2.0 | CUDA C++ | Allreduce through peer memory opened with `cudaIpcOpenMemHandle` (`custom_all_reduce.cuh:145-147`). Each rank writes its expected counter into every peer's `Signal` and waits for its own. Limit 8 MB at 2 GPUs (`custom_all_reduce.py:122`). | Gives the 2-stage shape and the barrier pattern. The IPC part needs P2P, so it is blocked on B50 until row 9 passes. The barrier and 2-stage shapes can move to mapped host memory. | M | unmeasured in this file | absent. Gated on row 9. |
| 6 | oneCCL `allreduce_small_sycl`: device triple buffer, LSC atomic counters on peer sync buffers, self-reset | oneCCL @51ce6398 `deps/libccl/src/coll/algorithms/allreduce/sycl/allreduce_small_sycl.hpp:109` (`malloc_device` triple buffer), `:113-124` (Level Zero IPC exchange of sync buffers), `:302-356` (`lsc_atomic_update` inc/add on peer counters), `:397-414` (reset) | Apache-2.0 | SYCL/ESIMD | One kernel per allreduce: threads write, atomic-add to a counter on each peer, spin on the local counter, then read peer buffers. | The SYCL/ESIMD form of row 5 on Intel, with the LSC atomics we would need. It uses Level Zero IPC, so it needs peer device memory access and is P2P-gated. | L | unmeasured here | absent. Gated on row 9. |
| 7 | llama.cpp Vulkan host bridge: device signals a done semaphore; a host thread releases go once peers are done (spin 200 µs, then condvar) | momoe vendor (MIT) `src/metal/ggml/src/ggml-vulkan/ggml-vulkan-comm.cpp:34-36` (two modes), `:71` (spin budget), `:189-230` (bridge loop), `:282-290` (signal and wait), `:271-279` (host barriers). Not in the ref llama.cpp pin. | MIT (`momoe/LICENSE`) | C++ | Non-P2P allreduce. The device never waits on the host queue; a host thread relays the done/go handshake on timeline semaphores. | Fallback if device-side spins are not visible across the B50 cards. The queue thread is not blocked, but the relay still adds host latency, so it is not a device spin. | M | unmeasured | absent |
| 8 | SGLang custom allreduce v2: pick 1shot_push, 1shot_pull or 2shot_pull by size and graph state; device pointer table for graph inputs | SGLang @084a5e9a `python/sglang/kernels/aot/csrc/allreduce/custom_all_reduce.cuh`; `python/sglang/srt/distributed/device_communicators/custom_all_reduce_v2.py` (module docstring: three algorithms; `_peer_ptr_table`) | Apache-2.0 (LICENSE) | CUDA C++ / Python | Chooses one-shot push (write to peers), one-shot pull (read peers) or two-shot pull per size. Graph-captured inputs are resolved through a device pointer table at replay. | The size-based choice is a cheap policy for our host glue. The pointer table maps to SYCL graph replay if comm is ever captured (STRATA §3). | S (policy) to M (table) | unmeasured | absent. Reference only. |
| 9 | Probe, no code: Level Zero peer access between the two B50s, and whether a card-A write to mapped host memory is seen by a card-B spin in µs | Our stack. APIs: `zeDeviceCanAccessPeer`, `zeMemGetIpcHandle` (used at oneCCL `allreduce_small_sycl.cpp:113-124`) | n/a | C (ze) | Gate for rows 5 and 6, and the choice between 1 and 7. Measure, do not assume. | "No verified P2P" is the stated state. This probe decides whether any IPC design is on the table. It also answers the open item in STRATA §6 (visibility latency), which row 1 depends on. | S (small probe; GPU job, owner approval) | unmeasured | not run. Needs owner approval (GPU). |
| 10 | llm-scaler fused residual-add + RMSNorm + GEMV kernels (`resadd_norm_gemv_int4.h`): one launch instead of three | llm-scaler @01fbfd74 `vllm/custom-esimd-kernels-vllm/csrc/xpu/esimd_kernels/norm_gemv_int4.h`, `resadd_norm_gemv_int4.h` (file names checked; no line pins read) | Apache-2.0 | ESIMD C++ | Fuses residual add, RMSNorm and an int4 GEMV into one kernel. | Our pass has ~4,556 launches (STRATA §2c, `b50-link-runs/s1/d01a-27b-report.md`). Fewer launches cut per-token queue overhead. Check first whether ggml-sycl already fuses ADD + RMS_NORM. Port the fusion idea for GGUF, not the int4 kernel (`intel-kernels.md` §8: GGUF needs a repack). | M | unmeasured | absent (check ggml-sycl fusion first) |
| 11 | llm-scaler 1-D `block_load` for decode GEMV: contiguous 1-D loads along K instead of 2-D | llm-scaler @01fbfd74 `csrc/moe_batch/moe_decode_gemv.h:6-10` (comment: 16-byte 2-D loads cap MoE decode at ~316 GB/s vs ~574 GB/s dense; 1-D `block_load` is the fix) | Apache-2.0 | ESIMD C++ | Changes the load shape of decode GEMV to contiguous 1-D reads along K. | Decode is bandwidth-bound (roofline 37 ms/pass, b50-link). If our mmvq dense path uses narrow loads, this is a cheap test. The numbers are the authors' on a B60/B70-class device, not B50. **(guess)** our mmvq may already use wide loads. | S (test) | comment claim only | absent. Check our mmvq load width before porting. |

Top pick: row 1. It is MIT, it is in our own vendor tree, it has the same memory model we have, and it names the exact cost we measured. Build it with row 9's visibility number in hand. Rows 5 and 6 are the faster path only if row 9 shows P2P; row 7 is the fallback if device spins are not visible across cards.

Reviewed and left out:
- OpenVINO GPU: GitHub code search for `allreduce` in `openvinotoolkit/openvino` under `src/plugins/intel_gpu` returned no hits. This is a search-based negative, not a full audit.
- vllm-xpu-kernels and llm-scaler vendored trees: grep of `autoengine/vendor/` for allreduce / ccl / lamport / ipc finds no XPU allreduce, only the llama.cpp, momoe and dpct copies. The vLLM XPU comm path is not checked here.
- IPEX-LLM: archived; already dropped in `research/intel-kernels.md` §6.
- sFNX ring3 and the Strata SYCL doorbell: covered in `research/STRATA-DENSE-MULTIGPU.md` §2a-b; not repeated.
- llama.cpp #32058 `comm_exchange_fast` (tensor split only): already in PORT-CANDIDATES §1 "left out".
- XPU kernel sources (oneDNN int4/fp8 GEMM, sycl-tla mixed-dtype, vllm-xpu attention, llm-scaler MoE GEMM): covered in `research/intel-kernels.md` §8; not repeated.

Open items for the lead:
1. Row 9 probe is the first thing to run. It needs a GPU job, so it goes through the owner.
2. The -0.0 sentinel (row 4) and the 16-byte store atomicity (row 3) both depend on Xe2 behaviour. Neither is verified on B50 here.
3. Row 1's CUDA file uses `ggml_cuda_memcpy_1` vector copies. The SYCL port needs the same width control, which is not checked.

## li58 speculative decoding, KV/prefix caching, CPU/GPU MoE scheduling (b50-haiku-specdec, 2026-11-13)

Scope: li58 part B. Read-only research by b50-haiku-specdec (Haiku 5.5). Nothing built, run or downloaded. No GPU jobs.
Method: local reads of PORT-CANDIDATES.md, research/STRATA-DENSE-MULTIGPU.md, WORK-SPLITS-SURVEY.md, OMLX-SSD-KV.md, ITERATIONS.md:57, and the fork trees under `engine/llama-unsloth/` (`common/speculative.cpp`, `src/models/*.cpp`). Remote: `gh api` (licence SPDX, default-branch HEAD SHA, file listings), HF hub search, `gh search prs --repo ggml-org/llama.cpp`, and web search.
Labels: **measured** = a number in a cited source, on hardware named there (not reproduced). **unmeasured** = plausible from code or paper reading. **(guess)** = my inference. HEAD SHAs are the default branch at 2026-11-13, not pinned. Licences are GitHub SPDX unless noted.

### 0. Already in our fork: verify, do not port

| item | where in our fork | note |
|---|---|---|
| `draft-eagle3` (EAGLE-3 runtime, 3 target-layer taps) | `common/speculative.cpp:77`, impl `:516`; `src/models/eagle3.cpp:3-14` (requires 3 `target_layer_ids`) | Qwen-family taps exist: `t_layer_inp` is set in `qwen35.cpp:160`, `qwen35moe.cpp:179`, `qwen3next.cpp:153`. **(guess)** Qwen3.8 uses the same arch names. |
| `draft-dflash`, incl. DFlash2 probabilistic drafting | `common/speculative.cpp:79`, impl `:984`, `is_dflash2` `:1010` | No 27B drafter on disk (ITERATIONS.md:57). See row 1. |
| `draft-dspark` (Markov head, anchor-first block) | `common/speculative.cpp:80`, `:1018` | Not in our notes before this row. Check whether any published drafter exists for our models. |
| ngram types (`ngram-simple`, `ngram-map-k*`) | `common/speculative.cpp:81-83` | Already covered by PORT-CANDIDATES candidate 7. |
| Lookahead decoding example | `examples/lookahead/`, `examples/lookup/` | Example only, not wired as a `--spec-type`. See row 4. |
| **Tree verification** | none. No `tree` match in `common/speculative.cpp`; upstream `gh search prs --repo ggml-org/llama.cpp "tree speculative"` returned 0 hits | Chain verify only. See row 3. |

### 1. Published draft heads for our models (HF hub; listed, NOT downloaded)

| model repo | base | licence (HF tag) | notes |
|---|---|---|---|
| `EAGLE-Corp/Qwen3.8-27B-EAGLE4` | Qwen3.8-27B | `license:other` (custom) | EAGLE-4 head, created 2026-10-07, 3.7K downloads. Licence text not read. A secondary source calls it custom, source-available (explainx.ai). Read the LICENSE on HF before any download. |
| `quimmedes/Qwen3.8-27B-EAGLE4-GGUF` | the above | `license:other` | GGUF mirror (created 2026-10-21). Would be the llama.cpp input. |
| `z-lab/Qwen3.8-27B-DFlash2` | Qwen3.8-27B | (base of the derivatives below; z-lab repo itself not returned by search) | Official DFlash2 drafter, the one ITERATIONS.md:57 names. |
| `mrchuy/Qwen3.8-27B-DFlash-drafter-bootstrap-GGUF` | Qwen3.8-27B | not checked | Ready-made GGUF DFlash drafter (1.3K downloads, created 2026-08-17). "Bootstrap" suggests a non-final build **(guess)**. |
| `Launch80/Qwen3.8-27B-DFlash2-Int4-baked-drafter`, `yuanlin2004/...-NVFP4-drafter`, `rwmacy/qwen3.8-27b-dflash-drafter-fp8-b70` | z-lab DFlash2 | `apache-2.0` (tags) | GPTQ, NVFP4, FP8 or specforge formats. Not usable directly in our GGUF path. The B70 one is a reference for Intel XPU. |
| Medusa heads for Qwen3.8 | — | — | `hub_repo_search "Qwen3.8 medusa head"`: 0 hits. |
| EAGLE/DFlash/Medusa drafter for **Flash-Next** (MoE) | — | — | `"Qwen3.8 eagle"`, `"Flash-Next speculative draft head"`, `"Qwen3.8 Flash Next MTP"`: 0 hits for Flash-Next. Its only head is the native MTP head. |

### 2. Ranked candidates (expected gain divided by effort, on the 27B and Flash-Next)

Licence rule: MIT/Apache/BSD may be ported with the upstream header. GPL/AGPL = idea only (none found in this list). Custom model licences need owner review before any weights are used.

| rank | candidate | source (pin) | licence | lang | what it does | why it should help on B50/SYCL | effort | evidence | status in our fork |
|---|---|---|---|---|---|---|---|---|---|
| **1** | DFlash2 block drafter for Qwen3.8-27B | `z-lab/dflash` @07ebd93 (`dflash` converter; drafter `z-lab/Qwen3.8-27B-DFlash2`); fork `speculative.cpp:984-1010`; llama.cpp PR #31904 (open) | MIT (repo); drafter licence not read (derivatives tagged apache-2.0) | C++ (fork), Python (converter) | Block-diffusion drafter conditioned on target hidden states. Drafts a whole block (7 tokens for the 27B, ITERATIONS.md:57) in one drafter pass, not a chain of MTP steps. | Our MTP is 3 chained head steps (63–89 % acceptance, PORT-CANDIDATES §1). A block drafter amortises the draft cost per accepted token. Verify is the same chain verify we already have. | **S**: convert with `convert_hf_to_gguf.py --target-model-dir`, then one gated run. The download is the owner's call (ITERATIONS.md:57). | measured on **other hardware and model**: Apple M5 Max, Metal, Ripple-65B (PR #31904 body): no draft 14.5 t/s; n_max 4 19.3 t/s (acc. len 2.24); n_max 8 9.3 t/s (acc. len 2.13). Greedy output identical at n_max 4. On B50/27B: **unmeasured**. Cap n_max near 4, not 8. | **in fork**; no drafter GGUF on disk; not run |
| **2** | Prefetch / deferral for the SSD expert tier (overlap NVMe expert reads with the GPU attention of the next layer) | KTransformers `kvcache-ai/KTransformers` @ca198c5 (Expert Deferral, as cited in WORK-SPLITS-SURVEY §3 row KTransformers); our tier (inferssd fork): `engine/inferssd/engine/ggml/src/ggml-cpu/ssd/cpu-sink.cpp`, `engine/inferssd/engine/ggml/src/ggml-ssd/stream/runtime.cpp` | Apache-2.0 | C++/Python | Routes layer L+1's experts from layer L's router output (or from the MTP head's view) and reads them from NVMe while layer L computes on the GPU. Deferral is the same overlap idea as the pipeline windows in STRATA §3. | Flash-Next's decode is probably bound by expert reads, not by GPU compute **(guess; not profiled)**. Overlapping them is the largest MoE-side lever on paper. KTransformers' AMX kernels are not needed; only the scheduling idea is. | **M**. First grep the fork for an existing prefetch (`ggml-ssd` stream runtime, inferssd fork). If one exists, extend its distance. | **unmeasured**. NVMe read rate on MS02 is unmeasured (OMLX-SSD-KV.md §4). | **absent as a design**; check `ggml-ssd/stream/` in the inferssd fork for existing prefetch first |
| **3** | Fiddler-style per-expert placement at decode: copy the expert to GPU, or compute it on CPU | `efeslab/fiddler` @227715b (ICLR 2025, arXiv 2402.07033); README claims in web summary only | **Apache-2.0** (gh SPDX; the repo calls itself a proof of concept) | Python + CUDA (guess) | For each non-resident expert, choose by cost model between copying weights over PCIe and running the expert on CPU. At decode, batch 1, the CPU vector × matrix is small. | Our n-cpu-moe fixes the placement at load time and the SSD tier streams. Fiddler's choice is per token. Flash-Next's MoE decode has exactly this trade-off: GPU1 PCIe 4 x4 at ~6.8 GB/s (STRATA §1) vs AVX2 expert compute. | **M**: a cost model and dispatch in the Rust host glue; the CPU expert kernel exists (`ggml-cpu/ssd/cpu-sink.cpp`, inferssd fork). | web summary only: README claims >3 t/s for unquantised Mixtral-8x7B on a 24 GB GPU (not checked; other hardware). **unmeasured** for us. | **absent**; partly covered by n-cpu-moe and the CPU sink |
| 4 | Qwen3.8-27B EAGLE-4 head through the existing `draft-eagle3` runtime | `EAGLE-Corp/Qwen3.8-27B-EAGLE4` (HF, custom licence); fork `speculative.cpp:516`, `eagle3.cpp:3-14` | **custom (`license:other`)**. Not portable code; weights only after the licence is read | C++ (fork) | EAGLE-family draft from 3 target-layer features. Could be a weights-only test of an existing runtime. | Same chain-verify cost as MTP. Only useful if the head beats the MTP head per accepted token. | **S** if the tensor names map onto `draft-eagle3`; **M** otherwise. **(guess)** on the mapping; not checked. | none on our hardware. Vendor claims in secondary blogs (961.6 t/s on B300) are not used. | **absent**; no GGUF tested |
| 5 | Tree verification on the MTP head (EAGLE-2-style: top-2 at depth 1, verify a small tree in one batch) | `SafeAILab/EAGLE` @cb7e084 (`LICENSE` Apache-2.0 text; `eagle/model/ea_model.py`, `cnets.py`: tree construction, not line-checked) | Apache-2.0 | Python → C++ | Multiple candidates per depth, verified with a tree mask. Keeps the verify batch size equal to the node count. | Our MTP is chain-only at depth ≤3. A tree raises accepted tokens per step when the top-1 misses, and the wide mat-vec for n = 2..8 (PORT-CANDIDATES rank 2) makes the bigger batch cheap. | **M–L**. Tree mask in the full-attention layers is easy. **Blocker (guess):** DeltaNet recurrent state cannot be masked per branch; each branch needs a state rollback, which is the Strata rollback idea (STRATA §2). | unmeasured | **absent** (no tree path in `speculative.cpp`) |
| 6 | Lookahead decoding (Jacobi iteration + n-gram pool; no draft weights) | `hao-ai-lab/LookaheadDecoding` @eed010d | Apache-2.0 | C++ (fork example), Python (upstream) | Builds candidate n-grams from the target's own Jacobi iterations and verifies W×N candidates per step. | Needs no drafter and no training, so it applies to both models as they are. Each step is a wide verify batch, so it pays only if verify cost is flat in rows. Strata measured 16.1 ms at 1 row vs 24.8 ms at 8 rows on 880 GB/s cards (STRATA §3). On a bandwidth-bound B50 expect a small gain. | **M** (wire the example as a spec type) | paper claims only (not checked here). **unmeasured** on B50. | **example only** (`examples/lookahead/`) |
| 7 | SGLang radix prefix tree + hybrid-state checkpoints with a host/storage tier and prefetch | `sgl-project/sglang` @084a5e9: `python/sglang/srt/mem_cache/radix_cache.py` (31.7 KB), `hicache_storage.py`, `storage_prefetch.py`, `l2_transfer.py`, `host_memory.py`, `mamba_checkpoint_pool.py`, `hybrid_cache/` (paths from `gh api` listing; no lines checked) | Apache-2.0 | Python | Radix tree of token prefixes shared across requests (branch-level sharing, not whole-slot). A host→storage tier with prefetch on prefix match. For hybrid (Mamba/GDN-style) models, recurrent-state checkpoints at block boundaries. | Beyond what we have: slot files are whole-slot with one prefix each, and `--cache-ram` is FIFO (OMLX-SSD-KV.md §2). Our fork already saves 2 context checkpoints per slot file (OMLX-SSD-KV.md "Measured cheap options", item 2). The new part is radix sharing and prefetch. Our warm TTFT is already 20–30x (OMLX-SSD-KV.md), so the gain is incremental. | **L** (Python → Rust data structures; no Python in the hot path) | our own 20–30x warm TTFT (measured, OMLX-SSD-KV.md). Radix/prefetch gain **unmeasured**. | **partly in fork** (slot save/restore, cache-ram, checkpoints) |
| 8 | EAGLE-3 head trained for Flash-Next (MoE) | `SafeAILab/EAGLE` @cb7e084 (training code under `eagle/`; Apache-2.0); runtime in fork (row 0) | Apache-2.0 | Python (train), C++ (fork) | Trained EAGLE-3 draft for the MoE target. | Low for MoE: verify of T tokens touches up to T × k experts, so a longer draft costs more expert I/O. MTP already covers the head. No published Flash-Next head (section 1). | **L**: training data and GPU time, which needs per-run approval | none | **absent** |
| 9 | Medusa heads (K heads on the last hidden state, tree verify) | `FasterDecoding/Medusa` @e2a5d20 (Apache-2.0) | Apache-2.0 | Python | K parallel heads, tree verify. | Same job as the native MTP head we already have. Needs per-target training. No Qwen3.8 Medusa head published (section 1). | **L** (training) | none | **absent**. Design reference only. |
| 10 | LMCache chunked KV (local disk and remote backends) | `LMCache/LMCache` @636a1b2 (dev branch; pushed 2026-11-13) | Apache-2.0 | Python | Chunked KV connector for vLLM and SGLang with local-disk and remote backends. | Chunk reuse at non-prefix positions needs position-independent KV. The hybrid 27B does not allow KV shift (OMLX-SSD-KV.md "Measured", item 3), so the main feature does not apply. Largely duplicates row 7 and OMLX option 4. | **L** (vLLM/SGLang connector API) | none on our stack | **absent** |
| 11 | MoE-Lightning (CGOPipe: CPU, GPU and I/O pipelined; paged weights) | arXiv 2411.11217 (UC Berkeley). **No code repo found** (web search, 2026-11-13) | unknown (no code) | — | Offline batch-throughput MoE inference on memory-limited GPUs; schedule plus a roofline performance model. | Its gain is for batched offline work (paper: up to 10.3x over offload systems on Mixtral 8x7B, T4, batch). Our target is single-stream decode, so little transfers. The HRM roofline is a useful way to model row 2. | **L** | paper claims only | **absent**. Idea only. |
| 12 | Mooncake disaggregated KV pool (Transfer Engine, RDMA/TCP) | `kvcache-ai/Mooncake` @1067cb0 (Apache-2.0) | Apache-2.0 | C++ | KV pool over RDMA/TCP for disaggregated prefill and decode across nodes. | Needs multiple nodes and RDMA. We have one host with two cards and no P2P. Not applicable now. | **L** | none | **n/a** |

### 3. What works with the MTP head we already have

- **Native MTP** (chain, depth ≤3, the head's own hidden state): no extra weights. It is the baseline. Our measurement: 35B-A3B MTP n=2 gives 45.5 vs 43.7 t/s without (+4 %), acceptance 0.831 (`research/measured.md:51`).
- **EAGLE-3 / DFlash / EAGLE-4**: need their own weights. EAGLE-family needs 3 target taps (exist for qwen35/qwen35moe/qwen3next). DFlash needs a block drafter (row 1). Only one drafter can run per target.
- **Medusa**: needs trained heads per target. None published for Qwen3.8. Skip.
- **Tree verify**: works with the MTP head (row 5). Blocked by per-branch DeltaNet state, not by the head.
- **Lookahead**: works with no weights (row 6).
- **Dynamic draft length**: PORT-CANDIDATES rank 3 (#27210). Not repeated here.

### 4. Left out (duplicate or not applicable)

| item | reason |
|---|---|
| PowerInfer hot/cold neurons (`Tiiny-AI/PowerInfer` @8bd56d6, MIT) | Already rated low in WORK-SPLITS-SURVEY §3 (Qwen3.8 FFN is not ReLU-sparse, **guess**). Re-checked, same result. |
| KTransformers AMX expert kernels | We have AVX2 only (WORK-SPLITS-SURVEY §3). Only row 2's scheduling idea transfers. |
| vLLM v1 prefix caching (`vllm/v1/core/kv_cache_utils.py`, `block_pool.py`, Apache-2.0) | Duplicates OMLX-SSD-KV.md option 4 (block hash chain). Not re-listed. |
| oMLX SSD KV (Apple MLX) | Already in OMLX-SSD-KV.md. |

### 5. Method notes and limits

- No builds, no runs, no model downloads. All performance numbers are from the cited sources on other hardware; none reproduced on B50.
- Not checked: Fiddler's LICENSE file (SPDX read via `gh api`, which says Apache-2.0); the EAGLE-4 tensor names (so the `draft-eagle3` mapping in row 4 is a guess); the SGLang file line numbers; the z-lab DFlash2 drafter licence.
- The owner must read the EAGLE-4 licence (row 4) and approve the DFlash2 download (row 1) before either is used.

## li59 activation sparsity / PowerInfer (b50-haiku-sparse, 2026-11-13)

Scope: li59 reading half. Read-only research by b50-haiku-sparse (Haiku 5.5). Nothing built, run, benchmarked or downloaded; no GPU jobs, no model files touched.
Method: shallow clones (source only) of `Tiiny-AI/PowerInfer` (HEAD 8bd56d69, same pin as `research/sources.md`), `FasterDecoding/TEAL`, `ScalingIntelligence/CATS`, `VITA-Group/R-Sparse` under `~/noevia-work/research-src/`; local reads of `DESIGN.md`, `ITERATIONS.md` (19:20Z, 19:35Z, 10:28Z entries), `PORT-CANDIDATES.md`; web search for papers and the Tiiny claim.
Labels: **measured** = number in a cited source (hardware as stated there, not reproduced). **unmeasured** = code or arithmetic only. **(guess)** = my inference. Licence from the repo root LICENSE; R-Sparse has no LICENSE file in its clone, so it is **unknown**.

### 0. Answers to the four questions

**PowerInfer (1), how it works.**
- Hot/cold is an offline split. A profiler writes per-layer neuron activation counts (`activation_{i}.pt`); `powerinfer-py/powerinfer/export_split.py:append_gpu_idx` takes the top-k per layer and writes `blk.N.gpu_idx` (0/1 mask) and `blk.N.gpu_bucket` (sorted GPU-neuron to original-neuron map). `powerinfer-py/powerinfer/solver.py:solve_gpu_split` picks the k with a GLPK ILP under a VRAM budget.
- Runtime: `llama.cpp:4623-4645` (`llm_build_sparse_axpy`) runs a CPU `ggml_axpy` over the cold neurons and a GPU `ggml_axpy` over `wt_gpu` with `gpu_bucket`, then adds the two. Load-time split ratio is at `llama.cpp:2850-2870`; fields at `llama.cpp:1374-1378`.
- Predictor: a per-layer low-rank MLP, `n_embd -> rank -> n_ff`, ReLU in between (`llama.cpp:3263-3264`, `:4687-4695`). Weights come from HF predictor repos. Only ReLU-type FFNs (ReluLLaMA, ProSparse, Bamboo, Falcon-ReLU) have them. Qwen3.8 has none. (guess: none is published for our models.)
- Neuron skip: a row is skipped when its predictor score is below `sparse_pred_threshold` (`ggml.c:14051`, `:14427`; CUDA `ggml-cuda.cu:4555`, `:4695`). Rows are weight rows, so the layout is row-major with the input dim contiguous (`ggml.c:14030+`, asserts `nb00 == type size`).
- Quant support: CUDA sparse path handles F16 (dequantised) and **Q4_0 only**; anything else asserts (`ggml-cuda.cu:8787-8801`). The CPU path uses `vec_dot` for any type but assumes the same row layout.
- Headline numbers (**measured**, RTX 4090, ReLU models, fp16): up to 11x vs llama.cpp on Falcon-40B, 3x on Llama-2-70B (`PowerInfer/README.md:29`, `:263`); paper avg 7.23x (SOSP'24, from search summary). Predictors take about 7 GB and over 30 % of VRAM for 30B models (slides, via search).

**PowerInfer SYCL port (1), cost.** Not worth it as a kernel port. The gain is ReLU zeros, and our FFNs are SwiGLU with no exact zeros. The sparse kernels are CUDA only and cover Q4_0/F16 only, while our tensors are Q4_K/IQ3_XXS. Porting the predictor means training one per model. Cheap parts that do transfer: the GPU/CPU merge pattern (`llm_build_sparse_axpy`) and the ILP/greedy placement formulation (`solver.py`, MIT, about 90 lines, `cvxopt` dependency).

**Activation sparsity for SwiGLU (2).** All three methods threshold |activation| at run time with no retraining. Calibration is a per-module histogram or quantile of activations on a small corpus.

- **TEAL** (MIT). Mask each FFN input channel with |x| below a per-module threshold (`teal/utils/utils.py:9-52`; threshold from `Distribution.icdf(0.5+s/2)`, `:28-29`, `:73-124`). Applied to gate/up inputs and the down input (`teal/teal/mlp.py:32-45`). The Triton GEMV loads only the weight rows whose input is non-zero (`teal/kernels/sparse_gemv.py:62-80`). That needs **column-major** weights (`:~100` "weight should be column major"). Per-layer sparsities come from a greedy search (`teal/teal/greedyopt.py`). Reported (paper/README, **measured**): 40 % / 50 % model-wide sparsity with minimal loss on Llama-2/3 and Mistral 7B-70B; up to 1.53x / 1.8x single-batch decode on A6000 and A100, fp16, GPT-Fast + CUDA graphs. README: quantised sparse kernels are **not supported**; speculative decoding untested.
- **CATS** (MIT, `ScalingIntelligence/CATS`). Threshold on gate output (post-SiLU) and skip the matching up/down channels (`cats/experiments/models/sparse_mistral/sparse_silu.py:851-996`, `dead_threshold`). Gate stays dense. Reported (**measured**, ICLR/CoLM 2024 paper): 50 % sparsity on Llama-2-7B and Mistral-7B with 1-2 % downstream loss; about 15 % wall-clock decode gain with a Triton kernel (from search summary of the paper; the paper's hardware not checked).
- **R-Sparse** (licence unknown). Per-channel scale plus threshold (`rsparse/models/modeling_llama.py:51-65`). Dropped channels go through a low-rank SVD residual `V diag(S) U^T` (`:104-134`). Adds an SVD factor per matrix. Reported 43 % end-to-end gain at 50 % with custom kernels (**second-hand**, from an aggregator summary of arXiv 2504.19449; not checked against the paper).

Common blocker for us: **row-major k-quant layout**. In llama.cpp a row's input dim is contiguous in 32- or 256-element blocks. Skipping random input channels inside a block saves no bytes. Savings need either block-aligned sparsity or a column-major (input-major) repack of the FFN weights, which none of the three ships for GGUF. The reported speedups are fp16/bf16 on GPUs, not quantised.

**Tiiny's "GPT-OSS-120B int4 at 20 t/s" (3).**
- Source: `PowerInfer/README.md:13`, a news line dated 2026/1/5: "Tiiny AI Pocket Lab ... runs GPT-OSS-120B (int4) locally at 20 tokens/s. Featured at CES 2026." Press (search summaries) gives 12-core ARMv9.2 CPU, NPU about 190 TOPS (Notebookcheck says 160), 80 GB LPDDR5X (about 48 GB reserved for the NPU), 1 TB storage, 65 W. **No memory bandwidth figure found.** The number was not independently verified, and the context length and whether it is decode-only are unknown.
- Bandwidth check (**(guess)**: active-parameter count from memory of the GPT-OSS model card, about 5.1 B active of 117 B total, not re-checked): an int4 MoE reads roughly 2.5-3 GB of active weights per token. 20 t/s then needs about 50-60 GB/s of effective reads. LPDDR5X on a 128-bit bus (about 135 GB/s at 8533 MT/s, **(guess)**) would cover this at about 40 % utilisation. **Plausible for a MoE.** A dense 120B int4 (about 60 GB per token) would need about 1.2 TB/s, so it is impossible. The claim therefore rests on MoE sparsity (guess: 4 of 128 experts active per token, from the model card, not re-checked), not on neuron sparsity. Press mentions TurboSparse and PowerInfer, but no Tiiny document ties the number to a named recipe.
- What applies to us: nothing new beyond what we already do. Our Flash-Next is also a MoE, so the same bytes-per-token argument holds. The lever is bytes read from slow tiers per token, which our hot-expert plan already targets.

**Predictor vs hot-expert tiering on Flash-Next (4).** See row 1 and the paragraph below the table.

### 1. Table (ranked by expected decode gain divided by effort, Flash-Next and 27B)

| rank | candidate | source (pin) | licence | lang | what it does | why it should help on B50/SYCL | effort | evidence | status in our fork |
|---|---|---|---|---|---|---|---|---|---|
| **1** | Static hot-expert GPU pin inside `MUL_MAT_ID` (PowerInfer hot/cold split at expert granularity) | PowerInfer `llama.cpp:4623-4645`, `:1374-1378`; `export_split.py` | MIT | C++/py | Per layer, keep the top-k experts by routing count on GPU, the rest on CPU. Merge the two partial outputs. | ITERATIONS 19:20Z trace: top 20 % of experts take 60 % of routes per layer. n-cpu-moe moves whole layers, so the hot set is not used today. | M-L (two-backend expert split in ggml-sycl, plus a planner). | unmeasured: estimate CPU expert work -60 % on the 42 CPU layers, decode toward about 25 t/s if CPU-bound (ITERATIONS 19:20Z). | absent (grep for `gpu_bucket`/`sparse_idx` in ggml-sycl: no hits) |
| **2** | Greedy/ILP placement (knapsack by routing count per byte) | PowerInfer `powerinfer-py/powerinfer/solver.py` | MIT | py | Choose (layer, expert) under a VRAM budget. Greedy is nearly as good for one knapsack. | Replaces ad hoc placement in the planner. Needs trace counts we already have (3,591 decode tokens). | S | unmeasured; formulation only | absent (planner.py picks layers, not experts) |
| 3 | Fused cross-layer router-hint prefetch (router of layer l applied to layer-l input predicts layer l+1 experts) | this doc; not in PowerInfer | n/a (our code) | C++ | Prefetch the next layer's likely experts with one small matmul folded into the router kernel. | A separate prefetch kernel gave +56 % hits but ~0 decode (ITERATIONS 10:28Z, ~6 extra GPU kernels per layer). Fusing removes the kernel cost. | S-M | measured: hits +56 %, decode ~0 (b50-cache, unfused) | the unfused nextmix was withdrawn; not enabled |
| 4 | TEAL input-channel thresholding on FFN (27B; Flash-Next experts as second step) | `teal/utils/utils.py:9-52`, `teal/kernels/sparse_gemv.py:62-80`, `teal/teal/mlp.py` | MIT | Py/Triton | Mask |x| < calibrated threshold on gate/up/down inputs; skip weight columns. | 27B decode is bandwidth-bound and FFN is most of the bytes (guess: about 70 %). Column skipping could cut FFN bytes by the sparsity. | L (column-major repack of Q4_K FFN, new GEMV on SYCL; no quant kernel upstream). | measured fp16 only: 1.53x at 40 %, 1.8x at 50 % (A6000/A100, paper). Quality: Llama/Mistral only; Qwen not measured. | absent |
| 5 | CATS gate-output thresholding (up/down only) | `cats/experiments/models/sparse_mistral/sparse_silu.py:851-996` | MIT | py/Triton | Threshold post-SiLU gate; skip the matching up/down channels. Gate stays dense. | Same layout problem as row 4, smaller saving (gate dense). Simpler threshold. | M-L | measured (paper): 50 % sparsity, 1-2 % loss; about 15 % decode gain (Triton, dense) | absent |
| 6 | R-Sparse (sparse channels plus low-rank residual) | `rsparse/models/modeling_llama.py:51-65`, `:104-134` | **unknown** (no LICENSE in clone) | py/Triton | Dropped channels go through an SVD residual; extra factor per matrix. | Largest reported gain, but blocked by licence and by the extra SVD memory on 16 GB cards. | L | second-hand: 43 % e2e at 50 % (aggregator summary, unchecked) | absent; do not port until licence is confirmed |
| 7 | SmallThinker expert cache plus expert bundle layout (io_uring prefetch, LRU) | `smallthinker/powerinfer/moe_sparse_pipeline/expert_cache.cpp:14-90`, `expert_bundle.cpp` | MIT (`smallthinker/LICENSE`) | C++ | One contiguous bundle per expert; async NVMe reads with LRU promotion. | Could tidy our SSD tier reads. NVMe ceiling already measured at about 4.2 GB/s (ITERATIONS 22:10Z), so the gain is small. | M | SmallThinker README: 30 t/s on i9 with 11.5 GiB (measured, CPU, not our hardware) | absent (SSD sink uses our own reader) |
| 8 | PowerInfer trained neuron predictor (low-rank ReLU MLP) | `llama.cpp:3263-3264`, `:4687-4695` | MIT (code); predictor weights licence unverified | C++ | Predict live FFN neurons per token from the layer input. | Does not fit SwiGLU or MoE: no ReLU zeros, and a trained predictor per model is required. Its ~6 extra kernels per layer cost as much as the prefetch case (row 3). | L | measured on ReLU fp16 models only | **do not port** |
| 9 | PowerInfer sparse axpy/GEMV kernels (CUDA) | `ggml-cuda.cu:4479-4800`, `:8787-8801`; `ggml.c:14030` | MIT | CUDA/C | Skip rows with predictor score below threshold; Q4_0/F16 only. | Needs exact zeros in the activation (ReLU). Our activations are dense after SiLU. | L | none for SwiGLU | **do not port** |

Rows 8 and 9 are listed so nobody re-derives them. Row 1 is the only one that changes the bytes per token on our two models.

### 2. Predictor vs routing-hint on Flash-Next (answer to 4)
- The MoE router is already an exact predictor for the current layer. Routing-hint prefetch (row 3) predicts the next layer's experts from this layer's hidden state, so the only real gain a learned predictor could add is lead time (predicting layer l+1 before its router runs).
- The ITERATIONS data says hit rate is not the bottleneck: +56 % hits gave about 0 decode when the prefetch cost kernels. A trained predictor adds the same kernel cost, so it can only win if it is fused into an existing kernel.
- **Where a predictor could beat routing-hint:** when top-k experts are unstable across tokens (acceptance drops in MTP verify batches, where 3 rows touch about 22 experts per layer vs 10). A predictor trained on the verify-batch union could cover that. Unmeasured.
- **Static hot set (row 1) is the cheaper first step.** Its hit rate is the static top-20 % share (60 % of routes per the trace, ITERATIONS 19:20Z). No predictor needed. Predicted CPU bytes per token can be computed from the existing trace before any GPU run.

### 3. How to test cheaply (top 2)

**Row 1, static hot-expert pin.**
- Model-free first: from the existing 0300 routing trace (3,591 decode tokens, 48 layers), compute the greedy top-k per layer under the current GPU byte budget; report predicted GPU hit rate and CPU expert bytes per token on a held-out split of the same trace (split by prompt, not by token). Pure Python, `python3 -I`, no GPU.
- Then one ae-quick and smoke/G2 pair against the current best (`043a`, `-ts 26,22 ncm 42`, MTP n=2): same byte budget, hot set as a per-expert split. Gate: smoke 8/10 or better, G2 pass, decode tok/s within 3 % noise. Owner must approve the run and the build (per-run approval rule), so this is a proposal, not something I started.
- Stop rule: if predicted CPU bytes/token drop less than 25 % versus n-cpu-moe at equal VRAM, drop the idea before writing C++.

**Row 4, TEAL-style FFN thresholding (27B).**
- Model-free first: a microbenchmark of a column-skipping Q4_K GEMV on one B50 (rust/nvme-bench style, `timeout` on every wait), at 0 / 40 / 50 % random input-channel skip, both row-major (expected: no byte saving) and column-major repack (expected: bytes scale with skip). This proves or kills the layout premise before any model run.
- Only if the microbench shows savings: one calibration pass on the 27B FFN inputs to get per-module thresholds (needs per-run approval), then ae-quick and crit-eval with the existing preserve gate (PPL ratio at most 1.05, mean KLD at most 0.05, p99 KLD at most 0.5, `protocol.json`).

### 4. Not for the port list
- Tiiny's device: no bandwidth figure, so no bandwidth-based recipe can be checked from their side.
- R-Sparse: no licence in the clone; flag to the owner before any reading of its code beyond this review.
- Predictor weights on HF: licence not checked (not needed while rows 8 and 9 stay rejected).

Sources: PowerInfer `README.md:13`, `:29`, `:263`; SOSP'24 arXiv 2312.12456; TEAL arXiv 2408.14690 and ICLR 2025 abstract; CATS arXiv 2404.08763; R-Sparse arXiv 2504.19449 (second-hand); Intel Arc Pro B50 datasheet (224 GB/s, 128-bit GDDR6, 16 GB, via search summary of Intel datasheet and StorageReview); Tiiny Pocket Lab press (search summaries, not verified).

## li59: activation sparsity (PowerInfer / TEAL)

Read-only research, 2026-11-13. Nothing was built or run. Details and arithmetic are in `research/ACT-SPARSITY.md`. Tags: [up] = measured upstream on other hardware; [hdr] = read from our GGUF header; [est] = estimate. Bytes per 27B pass [hdr]: 16.64 GB, of which 15.6 GB (94 %) is sparsifiable.

| rank | candidate | source (pin) | licence | expected gain (arithmetic) | cost | first experiment |
|---|---|---|---|---|---|---|
| 1 | TEAL input sparsity on all 7 projections of the 27B, with a SYCL split-K sparse-axpy kernel on **transposed** (input-channel-major) weights | `FasterDecoding/TEAL` @fb7373c; arXiv 2408.14690 | MIT (gh SPDX; not Apache) | Ideal: 16.64 → 10.40 GB at 40 % (1.60x), → 8.84 GB at 50 % (1.88x) [est]. Upstream: 1.42–1.53x at 40 % on A6000, 1.25x on A100 [up]. Ours: about 1.3x per pass at batch 1 [est]. With MTP verify (3 tokens), union sparsity is about 25–30 %, so ~1.15x [est]. Today only ~5 %, because 87 % of the step is the allreduce. Quality [up]: Llama-3-8B −1.9 pts at 40 % and −4.7 at 50 %. | **L**: per-quant transposed kernels, plus a transposed requant (BF16 download: owner approval), per-tensor calibration, a threshold op and a batch-union rule | One short GPU run of the existing container, no MTP, dumping `|x|` histograms of every matmul input on ~512 QA-named tokens. Offline: TEAL thresholds, union sparsity over 3-token windows, and the all-zero 32/256-block fraction. Go only if union is ≥ 35 %. |
| 2 | Block-sparse or channel-reordered input sparsity that keeps the row-major Q4_K layout | idea (TEAL / PowerInfer neuron reordering) | n/a | **~0**: at 40–50 % unstructured sparsity, the all-zero 256-block fraction is 1e-102 / 9e-78 and the 32-block fraction is 2e-13 / 2e-10. Even channels zero 90 % of the time give only 3.4 % of 32-blocks [est]. | S to try, but nothing to gain | Same histogram dump as row 1, item (c). This confirms the row should be dropped. |
| 3 | CATS gate-threshold FFN sparsity (skip up rows; down columns need transposed down) | `ScalingIntelligence/CATS`; arXiv 2404.08763 | MIT (gh SPDX) | 27B at 50 % FFN: 16.64 → 13.01 GB, 1.28x ideal [est]. Upstream: ~15 % wall-clock on 7B [up]. Degenerate at 40 % model-wide (PPL 7.6e4 in the TEAL paper) [up]. | **M** (up-row skip works on the row-major layout; down needs transposing) | Dominated by row 1; same dump. |
| 4 | CATS inside the Flash-Next CPU experts (640-wide SiLU experts) | as row 3 | MIT | Expert bytes/FLOPs −34 % at 50 % (up + down), −16 % with up rows only [est]. Expert reads are 0.84 GB/token, i.e. 14 ms at 60 GB/s [hdr], while a step takes 57 ms. So any gain needs the CPU to be compute-bound, which is unprofiled. Quality on fine-grained MoE is unpublished. | **S–M** (up-row skip in the CPU expert kernel) | Profile the CPU expert time per token first. Then a quality-only masking run on a QA eval. |
| 5 | PowerInfer hot/cold neurons + per-layer MLP predictor + sparse CUDA kernels | `Tiiny-AI/PowerInfer` @8bd56d6, `ggml-cuda.cu:4418-4757` (`dequantize_mul_mat_axpy_sparse*`, Q4_0/F16 only) | MIT | **None for us**: it needs ReLU/ReGLU (TurboSparse, SmallThinker) models. For MoE, the router is already an exact predictor. Hot-expert placement plus router-hint prefetch cover the same idea. The kernels are only a design reference for row 1. | — | none |
| 6 | Tiiny Pocket Lab GPT-OSS-120B "int4 20 t/s" recipe (logged, not a port) | PowerInfer README news 2026-01-05; third-party review (bay41) | — | [up] 16.85 t/s at 256 ctx, falling to 4.47 at 64K. Hardware: CIX P1 (32 GB, ~102 GB/s) plus a dNPU (48 GB, ~154 GB/s) over PCIe 4 x4. File `gpt_oss_120b_layer_27_36.q4_0_4x64.gguf` points to a static layer split across the two pools; 2.55 GB/token. No public evidence of neuron sparsity on GPT-OSS. It is MoE plus two-pool bandwidth: the same lever as our splits. | — | none |

## li60: deepseek-ai/deepinfer ideas (Apache-2.0; kernels NVIDIA/Ascend-only, so ideas only) (2026-11-13)
| idea | what | our status | expected gain | cost | first test |
|---|---|---|---|---|---|
| DSpark confidence-scheduled verification | draft confidence picks the draft length per step (max 5) instead of a fixed n | llama.cpp already has a greedy draft-confidence cutoff (`--spec-draft-p-min`) that stops drafting below p | MTP accept 0.57 (27B) / 0.60 (Flash-Next): fewer wasted verify rows when confidence is low, longer drafts when high; est. +3-8 % | none (flags) | 046a (27B) / 046b (Flash-Next): n_max 5 + p-min 0.6 vs n=2 |
| SWA bounded replay (YOCO-style prefill truncation) | layers with a sliding window replay only the window on prefill / restore | not applicable to the Phase 1 models (Qwen3.8 has no SWA layers; the 27B is DeltaNet + full attention) | - | - | Phase 2 (Gemma4 SWA) |
| async scheduling (CPU batch prep overlapped with the device run) | prepare the next batch / sampling on the host while the GPU runs | llama.cpp server is mostly synchronous per step; partly covered by b50-link (host waits) | small at batch 1 (host prep ≪ the 87 % allreduce wait); revisit after b50-link 2a | M | trace host time per step after b50-link 2a |

## li61 deepinfer survey (b50-haiku-deepinfer, 2026-11-13)

Source: `github.com/deepseek-ai/deepinfer` at `a679bb86` (2026-11-03), shallow clone in `~/noevia-work/research-src/deepinfer/`. Read-only; no scripts run. Licence: deepinfer **Apache-2.0** (`LICENSE:1`). Vendored kernel libs are git submodules, so they are not in the clone: FlashMLA, DeepGEMM, DeepEP, DeepSelect are **MIT** per the GitHub API. TileKernels is not a submodule at all. Their claims below come from the READMEs only (`gh api .../readme`), not their source. Evidence: **read** = read in source; **README** = repo text only; **guess** = my inference.

**Scope facts that shape everything:** deepinfer's only supported model is DeepSeek-V4.1-Flash (`README.md`, "Supported models"). Its hardware is NVIDIA SM100 and Ascend 950 only. Nothing targets Intel or Qwen. Its EPLB is gated on `ep_size > 1` (below), and our 2 GPUs run layer-split, not EP.

### Tree layout (read)
- `deepinfer/engine` (LLM engine), `deepinfer/worker` (CUDA-graph runner, cache engine), `deepinfer/model_executor/` (`eplb/`, `layers/tilelang_ops/`, `models/v4_modules/` for attn/moe/mlp/mhc/engram, `parallel_utils/`).
- `deepinfer/structure_output/` wraps **xgrammar** (`compiler.py:6-7`).
- `csrc/engine/`: C++ `scheduler.hpp` (1329 lines), `zos.cpp` (307 lines), `block_manager.hpp`.
- `tilelang_ops/` holds 35 files (~10.9k Python lines), with per-backend copies in `cuda/` and `asc/` only. There is no SYCL or Intel backend in the tree.
- `vendor/`: FlashMLA, DeepGEMM, DeepEP, DeepSelect, DeepEP-Ascend, DeepGEMM-Ascend (`.gitmodules`).

### Ranked table (expected gain / effort on Qwen3.8-27B and Flash-Next; gains are guesses unless marked)

| rank | candidate | source (pin) | licence | lang | what it does | why it should help on B50/SYCL | effort | evidence | status in our fork |
|---|---|---|---|---|---|---|---|---|---|
| **1** | **Windowed expert counts with periodic re-rank** (EPLB signal, adapted to hot-pin) | `deepinfer/model_executor/eplb/__init__.py:102-120` (ring of 100 step counts, `environ.py:122`), `:152-165`, `:256-260` (window all-reduced, then re-ranked) | Apache-2.0 | Python/torch | Keeps a ring buffer of per-expert token counts and re-ranks placement from the window, not a one-off trace. | Our `hot-experts` ranking is static (`rust/hot-experts/src/lib.rs:107-131`, a single offline TSV). A windowed version tracks drift between prompts. Gain only if routing drifts. Unmeasured. Guess: 0 to +5 % on Flash-Next. | M. A Rust host ring plus re-pin. Each re-pin copies expert bytes to VRAM, so the re-rank cadence must be rate-limited. | read | absent. Hot pins are offline (`engine/llama/HOTX.md`). **Test first, no GPU:** check whether top-20 % share is stable across two prompt-class traces. |
| 2 | **Minimax objective, if the two expert passes overlap** | `eplb/policy.py:43-45` objective `sum_steps max_rank load`; `:109-123` replica greedy | Apache-2.0 | Python/torch | Places experts to minimise the peak load across ranks, not the total. | Our pin splits each layer into two `MUL_MAT_ID` passes (`HOTX.md:12-20`), a GPU pass and a CPU cold pass, summed. If those overlap, per-layer time is `max(T_gpu, T_cpu)` and the pin set should balance the two, not maximise hits. Whether they overlap is **unverified** (ggml runs graph nodes in order; guess: serial). | M-L (scheduler change; the policy itself is ~20 lines of Rust). | read (policy). Overlap unverified. | absent. Pin set maximises hits (`hot-experts/src/lib.rs:107`). **Check a trace for CPU/GPU overlap** before any change. |
| 3 | Zero-overhead scheduling: prepare step n+1 from speculated tokens | `csrc/engine/zos.hpp:1-30`, `zos.cpp`, `deepinfer/config.py:14` (`scheduler_overhead = nextn + nextn+1`), `engine/engine_type.py:16-18` (default on for NORMAL/COMPLETION) | Apache-2.0 | C++ + Python | Builds the next batch's metadata before the sampled token is known, using the MTP draft tokens. | Overlaps host metadata prep with the device step. The same family as li60's async row, now with the mechanism: it works on draft tokens, so it fits our MTP path. Small at batch 1 (li60). | M | read | absent (llama.cpp host loop is synchronous). Revisit after b50-link 2a. |
| 4 | Deterministic seeded sampler (SplitMix64 keyed on seed and position) | `layers/tilelang_ops/random_sampling.py:11-40` (keyed on `seq_seeds`, `sample_positions`), `:58-68` hash, `:70` pure-PyTorch reference | Apache-2.0 | TileLang + PyTorch ref | Samples independent of batch size and row order. | No speed gain. Reproducible autoengine evals and A/B runs (same output for the same seed). Portable as CPU Rust in ~50 lines. | S | read | absent. Useful for evalq and A/B validity. |
| 5 | Radix-style top-k for large-vocab sampling | `DeepSelect` README (MIT): top-k ≤ 4096, fp32 CUDA only, 2-20x vs `torch.topk`, Ascend bf16 only | MIT | CUDA/Ascend | Fast top-k for the sampler and the DSA indexer. | Qwen3.8 vocab is ~248k (per candidate table 1). Top-k is a small share of decode (guess), so gain is small. Algorithm portable; the code is CUDA. | M | README only (algorithm in `docs/DeepSelect-deep-dive.md`, not read) | absent. Measure sampler share in a trace before porting. |
| 6 | Batch-invariant reductions (fixed reduction order) | `environ.py:204`, `runtime_config.py:63-67`, `models/v4_modules/attn.py:666`, `parallel_utils/userbuffer.py:79` (`allow_multiple_reduction`) | Apache-2.0 | Python + FlashMLA | Same logits for any batch composition. | Spec verify rows (n = k+1) and single-token decode can round differently, so accept decisions can depend on batch shape. Gain: correctness only, 0 speed. The kernel is FlashMLA CUDA. The principle (fixed reduction order in mmvq) is portable. | S to check, M to port | read + README ("NVIDIA only") | absent. Check whether verify and decode give bit-identical logits. |
| 7 | Structured outputs via xgrammar + bitmask kernel | `structure_output/compiler.py:6-9`, `structure_output/mask.py:5-7` (TileLang `apply_token_bitmask`), `matcher.py` | Apache-2.0 (xgrammar) | Python + TileLang | JSON/regex/EBNF masks applied to logits per step. | No speed gain. llama.cpp already has GBNF and json-schema grammar (guess, not checked in our fork). Not needed unless the owner wants it. | S (verify) | read | guess: present (`--grammar`, `--json-schema`). Verify, do not port. |
| 8 | EPLB replica greedy (`rebalance_experts_global`) | `eplb/policy.py:73-140` | Apache-2.0 | Python/torch | Adds replicas to the highest per-replica-load experts, then bin-packs onto ranks. | Only meaningful with EP ≥ 2. Our layer-split has no EP. It becomes relevant only if we move to EP=2 on both B50s with replicas. | L (needs EP) | read | not applicable (ep = 1). |
| 9 | Prefetch expert weights before compute | `DeepEP` README: `EPBuffer.lb_prefetch_weights` (NVLink) | MIT | CUDA | Prefetches expert weights and scales over NVLink before the expert GEMM. | Concept is the SSD-tier prefetch we already have (`b50-link` ring). Not portable: the mechanism is NVLink. Our B50s have no NVLink. | - | README only | not portable as code; concept covered by the ring prefetch. |

### Not portable (one line each, NVIDIA or Ascend only)
- **FlashMLA** (MIT, README): sparse MLA prefill and decode for DeepSeek-V4.1. Qwen3.8 has no MLA (li60 note), so there is nothing to apply it to.
- **DeepGEMM** (MIT, README): FP8/FP4 tensor-core GEMM and Mega MoE, SM90/SM100 JIT. Our IQ3_XXS experts are not FP8/FP4.
- **DeepEP** (MIT, README): NVLink and NCCL-Gin all-to-all for EP. Our B50s have no NVLink.
- **TileKernels** (MIT, README): TileLang MoE routing, FP8/FP4 quant, mHC, Engram; CUDA and Ascend backends only. Its top-k routing is already in llama.cpp.
- **TileLang ops in deepinfer** (`tilelang_ops/cuda`, `asc`): no SYCL backend in the tree (read). Algorithms only.
- **batch-invariant FlashMLA path**: NVIDIA only (README). Principle kept as item 6.

### Answer: would EPLB beat our routing-count knapsack for single-user decode on 2 GPUs + RAM + SSD?
**No, not as a policy. Two parts transfer.**
1. Our "knapsack" is already exact for what it models. Every expert has the same byte size, so a knapsack with equal weights is a top-N by per-token hit probability. `hot-experts/src/lib.rs:107-131` does exactly that. The per-layer device constraint (layers 42-47 on GPU1, `HOTX.md:83`) is the only extra constraint.
2. EPLB's objective balances load across ranks. It is only active when `ep_size > 1` (`eplb/__init__.py:133-134` returns early otherwise). Balancing makes sense when a token's experts run on several GPUs at once. Our layer-split runs one GPU per layer, so replicas would only spend VRAM, our scarce resource, without cutting the per-token critical path.
- Its signal (windowed counts, `:102-120`) and its counting scope differ from ours. EPLB counts all tokens including prefill (skipped only in the normal engine, `:83-84,149-150`). Our trace counts decode only (`lib.rs:1-12`), which is right for single-user decode.
- Rebalance cadence (read): ring of 100 steps (`environ.py:122`), first re-rank at 1/4 of the interval (`__init__.py:122-123`), counts all-gathered every 128 steps (`environ.py:125`). The interval itself has no default (`environ.py:123`).
- Weight movement is P2P/NCCL or intranode symmetric memory (`eplb/shuffle.py`, `__init__.py:195-220`). On B50/PCIe, copying experts is the real cost, so re-pins must be rare.

**Bottom line:** the EPLB-derived experiments worth running are item 1 (drift test, no GPU, on existing traces) and item 2 (check whether CPU and GPU expert passes overlap; if they do, the pin objective should change). Neither needs a deepinfer port.

### Notes and limits
- The vendored submodules were not fetched, so FlashMLA, DeepGEMM, DeepEP, DeepSelect and TileKernels were not read in source. Their claims are README-only.
- `DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL` has no default (`environ.py:123`). I did not determine what the engine does when it is unset.
- Nothing was run, built, or measured. All gains are guesses and say so.

## li62 MoE expert offload/prefetch and page-cache control (b50-haiku-moeio, 2026-11-13)

Scope: read-only. Nothing built, run, or downloaded. Skipped what section 0-li61 already covers (fiddler, PowerInfer expert cache, KTransformers deferral, MoE-Lightning, EPLB, DeepEP prefetch). Gains are guesses unless marked **measured**. Our measured fact that drives this: the 045a-045e ABAB runs (ITERATIONS.md, 20:40Z note) showed the CPU-expert mmap path swings 14.3-19.3 t/s @4K with page-cache state alone, so the +24 % pin claim was withdrawn.

Our page-cache facts (read, not changed): `engine/inferssd/engine/src/llama-mmap.cpp:193` O_DIRECT open; `:478-556` WILLNEED / RANDOM / DONTNEED + fadvise on expert ranges; `engine/llama-unsloth/src/llama-mmap.cpp:493` `MAP_POPULATE` when prefetch is set (reads the whole 76 GB map at load); io_uring blocked by container seccomp (ITERATIONS 002a); pread pool 4.0-4.3 GB/s vs io_uring 4.2-4.47 GB/s (+~5 %, measure-nvme row).

### Table (ranked by expected gain / effort)

| rank | project / paper (repo@commit or arXiv) | problem it solves | gain for our two models | port cost | licence | Intel fit | evidence |
|---|---|---|---|---|---|---|---|
| 1 | **Our own protocol: fadvise DONTNEED on the GGUF + fixed warm read + residency log** (vmtouch-style; idea source `hoytech/vmtouch` BSD-3, tool not run) | page-cache state changes CPU-expert decode by up to 35 % (045 ABAB) | 0 decode; makes every A/B valid. Needed before any `measured_best` change | S: ~60 lines Rust (`posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED)` works without root on clean pages; `mincore` for residency). No `drop_caches` (root). | ours / BSD-3 reference | CPU Rust, fully portable | **measured** (045 ABAB). The fix is harness-side. |
| 2 | Keep CPU experts out of mmap: serve them from the InferSSD sink's anonymous RAM cache (ITERATIONS 018a: "4950 RAM experts / 15.6 GB" preload) on the production n-cpu-moe path | the 045 CPU-expert path reads the mmap'd 76 GB file, so the page cache decides the speed | removes the swing; gain unknown, could be the 17-19 t/s the warm runs showed. Verify batches already go through the sink in union mode (025d). | M: config and routing of the 0300/045 layers into the sink; no new kernel | ours | SYCL sink exists (`ggml-cpu/ssd/cpu-sink.cpp`) | **measured** that the sink works (025d, 025f); **guess** on the decode gain for the 045 config. |
| 3 | llama.cpp PR #31469 `--moe-direct-io` (closed, 2026-11-10): out-of-core expert streaming, VRAM slot pool + exclusive host RAM victim cache, `MOE_DROP_MMAP` drops the GGUF page-cache backing | mmap thrash plus double caching when experts exceed VRAM+RAM | author's table (RTX 3060 12 GB, 16 GB RAM, Qwen3.8-Flash-Next IQ2_XS 68 GB): first pair 1.47/1.63 → 16.29/22.03 tok/s with `--moe-slots 5000`; byte-exact. Our case is the same shape. | L: 30+ files incl. CUDA graph and `moe_doorbell.cu`. Port the victim-cache and drop logic, not the CUDA parts. | MIT (llama.cpp root LICENSE; not re-read) | SYCL: M-L port; the drop/victim logic is backend-neutral | **measured by author**, CUDA only, PR closed so may not be merged. Unverified here. |
| 4 | `MAP_POPULATE` audit + llama.cpp PR #28055 (open: no MAP_POPULATE on Linux) + PR #24156 (open: `madvise(DONTNEED)` on dormant mmap source pages after CPU_REPACK) | load-time populate reads the full 76 GB map and evicts what the run needs; dormant source pages keep RSS up (13 GB saved on Qwen3-30B) | load-time determinism; memory headroom under the 18 GB rule. Not decode. | S: delete `MAP_POPULATE` at `unsloth/src/llama-mmap.cpp:493` for expert maps; check whether #24156's repack path applies to our IQ3_XXS (guess: not repacked) | MIT (llama.cpp) | CPU Rust/C, portable | **measured** by PR authors (CPU/CUDA, small models). Our effect unmeasured. |
| 5 | llama.cpp `llama_moe_cache` follow-ups: #29887 merged 2026-10-07 (in our unsloth fork: `llama-moe-cache.cpp`); open #32076 (no host syncs), #27861 (GPU-resident LRU), #30594 (profile prefill + zero-upload), #31095 (split at backend size limit) | host-resident experts cached in VRAM; each sync is expensive on some devices | #32076 says ~10 % on CUDA Linux, "huge" on Vulkan/Windows. Sync cost on SYCL unmeasured; may matter with our 2-GPU split. | S-M: check which of these is in our fork; port #32076's custom-op signalling idea (`GGML_OP_CUSTOM`) for SYCL | MIT (llama.cpp) | SYCL: kernels CUDA-specific (`moe-cpu-misses.cu`), the signalling design is portable | **author-measured** (CUDA ~10 %, Vulkan unstated). Guess for us. |
| 6 | MoE-Infinity `moe_infinity/memory/expert_priority_score.py:39-124` (frequency with layer decay `layer_decay`, LRU/LFU mix), `expert_prefetcher.py` | static hot-expert ranking (`rust/hot-experts`) does not adapt to the query | small; overlaps li61 row 1 (windowed EPLB counts). Adds a layer-distance term we lack. | S: score function in Rust, a few dozen lines | Apache-2.0 (LICENSE read via gh) | CPU Rust | read only (clone `research-src/moe-infinity` @5cd81f6). Gain: guess. |
| 7 | llama.cpp PR #31856 (closed, 2026-11-07) Panther Lake: `GGML_SYCL_MMID_SMALL_BATCH` (small-batch MoE for MTP verify), `GGML_SYCL_Q2_0_FAST`, `LLAMA_DIO_BOUNCE` direct-IO load via bounce buffer | Intel Xe MoE with MTP verify; the same class as our 3-row verify and our Q2_0 tier | author claims decode 12 → 27 tok/s on Flash-Next 177B Q2_0 (PTL iGPU, MTP). Which part gives that is not split out. Verify-batch MMID is our 019-025 hot path. | M: read `ggml-sycl/mmvq.cpp` diff for the small-batch path; compare with our verify-batch code | MIT (llama.cpp) | **SYCL direct** (same backend family) | **author-measured** (PTL). Closed: check whether any part merged. |
| 8 | llama.cpp PR #25294 (open, 2026-10-27) SSD expert streaming: O_DIRECT reads, per-layer `n_slots` expert slabs, async I/O pool, wave-partitional prefill | "each touched expert loaded once per ubatch" for prefill; keeps the page cache out of the path | prefill mainly (our 27B/Flash-Next prefill 50-234 t/s). Decode small. | M-L: the id-remap custom op and the I/O pool | MIT (llama.cpp) | CPU Rust/C; the op is backend-generic | **author-measured** only on OLMoE Q4_K_M (fits RAM). Bit-exact claimed. |
| 9 | ProMoE, arXiv 2410.22134 (repo `promoe-opensource/promoe`, pushed 2025-01-27) proactive prefetch of predicted experts | prefetch misses | overlaps PORT row "router-hint prefetch" (PowerInfer row 3, li59); no new mechanism we can see | — | **no licence** (repo `license` null): idea only | not portable as code | paper claims; repo not read. |
| 10 | HOBBIT, arXiv 2411.01433 (mixed-precision expert offload; cold experts loaded in low precision on a miss) | the cost of an expert miss on the CPU/SSD tier | could cut miss bytes for IQ3 experts: a lower-bit copy of the same expert on miss. Needs a second quantised copy on disk (download decision). | M-L | no repo found (search 2026-11-13) | idea only | paper claims only (authors say ~8k lines on llama.cpp, unreleased). |
| 11 | Pre-gated MoE, `ranggihwang/Pregated_MoE` (Apache-2.0; not read) | predicts layer l+1 experts one layer ahead via a pre-gate | same as PORT row "router-hint prefetch" (li59 row 3); no new gain | — | Apache-2.0 | idea only | not read. |
| 12 | io_uring expert reader (in our `nvme-bench`) | more NVMe queue depth | +~5 % measured (ITERATIONS measure-nvme); blocked by container seccomp (002a) | S, but the container must allow it | ours | CPU Rust | **measured** (small). Low priority. |
| 13 | AdapMoE (`PKU-SEC-Lab/AdapMoE`, pushed 2025-04-28), ExpertFlow (no repo found), SwapMoE (`MobileLLM/SwapMoE`, Apache-2.0, README + LICENSE only, last push 2024-10) | expert skip / swap | no usable code | — | AdapMoE: **no licence**; SwapMoE: empty | — | n/a. Ideas only, not checked further. |

### Answers to the three questions

1. **Is the swing fixable by our own code?** Yes, in two layers. (a) Harness: row 1, cold start (`DONTNEED` the GGUF) or a fixed warm read, then the residency log before each run. Do this before the ABAB reruns (045f-045i) are judged. (b) Engine: row 2, so CPU experts come from anonymous RAM, not from mmap.
2. **Does `--mlock` / `--no-mmap` / direct-io help?** Not as flags on the 76 GB file. `--no-mmap` loads all of it (does not fit the 61 GB, keep ≥18 GB free). Direct-io (#29749, #31321 merged) is a load-time bounce, not a decode fix. The decode fix is the victim-cache pattern in #31469 (row 3).
3. **Pinned expert cache sized under 18 GB:** the sink's 15.6 GB RAM cache (ITERATIONS 018a) already fits that rule. 61 GB minus the 18 GB floor leaves 43 GB, so the 15.6 GB anonymous cache fits well under it. Keep `MAP_POPULATE` off (row 4), or the load fills the page cache first and the file tail is what gets evicted.

### Not portable / skipped
- CUDA-only: #32076 kernels (`moe-cpu-misses.cu`), #31469 `moe_doorbell.cu`, `moe_predictor.cu`.
- Licence: ProMoE (none), AdapMoE (none).
- No code: HOBBIT, ExpertFlow, MoE-Lightning (already in section 0-li58).

### Evidence and limits
- **Measured here:** only our own ITERATIONS rows (045a-e, 025d/f, 018a, measure-nvme) and reading the source of `llama-mmap.cpp` (both trees) and MoE-Infinity. Nothing was run.
- **Author-measured, not reproduced:** #31469 (CUDA), #31856 (PTL), #32076 (CUDA ~10 %), #24156 (CPU/CUDA, small models), #25294 (OLMoE).
- **Guesses:** all gain numbers for our two models, and whether #31469 ever merged (closed, not checked for a follow-up PR).
- Licences: llama.cpp MIT assumed from its standard LICENSE (not re-read in this run). MoE-Infinity Apache-2.0 read via gh. ProMoE and AdapMoE have no licence on the repo.
- Clones (source only, not executed): `~/noevia-work/research-src/moe-infinity` @5cd81f6.

## li62 Intel-specific engines and kernels (b50-haiku-intel, 2026-11-13)

Scope: Intel engines and kernels for decode on Xe2 (BMG-G21, B50). Read-only. Nothing built, run, or downloaded; no GPU job, no model touched. Sources read: `gh api` raw files and `gh pr view` for ggml-org/llama.cpp, openvinotoolkit/openvino, oneapi-src/level-zero (no clones). Already covered and not repeated: `research/intel-kernels.md` (llm-scaler, vllm-xpu-kernels, sycl-tla, oneDNN, IPEX-LLM), PORT-CANDIDATES rows 0 and 1-5, `research/measured.md`, `DRIVER-RESEARCH.md`. Gains are author-reported on Arc B70 (BMG-G31) unless marked guess. None are reproduced here. All PRs below were OPEN on 2026-11-13.

| rank | project / paper | problem it solves | gain for our models (27B dense+MTP; Flash-Next IQ3_XXS MoE) | port cost | licence | Intel fit | evidence |
|---|---|---|---|---|---|---|---|
| 1 | llama.cpp PR #31968 "SYCL: tune FP16 FA tile config" (malsbat), `ggml/src/ggml-sycl/fattn-tile.hpp`, 34-line table | FA tile configs are stock for Arc; 34 of 47 rows retuned | Decode: Qwen3.6-27B-Q8 tg128 @d16k +7.8 %, Llama-8B Q5_K_M +32 %; pp512 flat. For our 27B: guess +5-10 % at depth, about 0 at short ctx | S (diff the table against our 1246-line `fattn-tile.hpp` first) | MIT | SYCL, direct | measured on B70 (G31), not B50 (G21); the table may not transfer; re-sweep on our card |
| 2 | Pinned-staging expert reads instead of mmap (idea; Level Zero copy queue, `zeMemAllocHost`) | Flash-Next CPU experts read through mmap of the 76 GB GGUF; page-cache state swings decode up to 35 % (`ITERATIONS.md:303`). Explicit reads into a pinned buffer remove the "what the last job left in cache" term | Mostly stability, not peak: the swing goes away. Mean gain unknown. The fork already has a pread pool (measure-nvme 4.0-4.3 GB/s, `ITERATIONS.md` 22:10Z) and a copy group queue (`llama/ggml/src/ggml-sycl/ssd/sycl-tier.cpp:512`). Check whether the RAM CPU-expert path still uses mmap | M | our code; Level Zero API (MIT) | SYCL / Level Zero C host | measured variance (`ITERATIONS.md:294-303`, hotx "FAILED"); the fix is a guess until the same run is repeated with the pool path |
| 3 | llama.cpp PR #31753 "sycl: add fused ADD, RMS_NORM, MUL and vectorize rms norm" (clemenswasser), new `ggml-sycl/fusion.cpp`, `norm.cpp` | Launch count per decode token: `bin_bcast<add>` 128 to 0; `rms_norm_mul` 209 to 81; new `add_rms_norm_mul` 128 (unitrace, 9 decodes) | tg128 Qwen3.8-27B Q3_K_P 13.09 to 13.53 (+3.4 %), pp4 +2.8 % (author). Guess +3 % on our 27B decode; more on small or MoE models | S-M (262 lines; our fork has `norm.cpp` but no `fusion.cpp`) | MIT | SYCL, direct | measured by author; the hardware is not in the text I read |
| 4 | IQ3_XXS / IQ3_S SYCL reorder (no upstream PR; IQ4 reorder is open PR #31998) | Our `reorder_qw` (`ggml-sycl.cpp:3606-3623`) covers only Q4_0, Q8_0, Q4_K, Q6_K. The IQ3 types Flash-Next uses (about 48 mentions in ITERATIONS) run unreordered wherever they sit on GPU | Only for IQ3 tensors on GPU (GPU expert cache, any GPU-resident IQ3 attention). PR #31998 on B70, `MUL_MAT` m=4096 k=14336: iq4_nl n=1 316 to 70 us (4.5x), n=8 2633 to 132 us (20x); iq4_xs only 1.2-1.5x. IQ3 gain = guess, probably between these | M (iq3 grid tables, reorder, mmvq variant) | MIT | SYCL, direct | IQ4_NL measured (#31998). IQ3 unmeasured. First step is a `test-backend-ops` MUL_MAT on iq3_xxs, which is a GPU job and needs owner approval |
| 5 | OpenVINO GPU GQA multi-token paged attention, MIXED stage (`src/plugins/intel_gpu/src/graph/impls/ocl_v2/sdpa/paged_attention_opt.cpp:132-235`, kernel `pa_small_q_opt.cl`), used for speculative verify | Verify windows: the fallback kernel reads the KV once per query token. The small-q DPAS kernel packs 8 query rows (tokens x heads of one KV group) per SIMD16 subgroup, so the KV is read once per group | Verify step (MTP n=2 gives 3 rows): KV reads 3x down to about 1x, so the gain grows with context. Decode unchanged. Guess: verify -20-40 % at 64-128K on 27B; zero if our `fattn-dpas` already reads KV once for n>1. Check that first | M-L (OpenCL to SYCL; `fattn-dpas.cpp` is the nearest base) | Apache-2.0 | SYCL port of OpenCL source | code comments only (`:173` crossover tokens^2 x ctx <= 64K "measured on Xe2/Xe3", no numbers in repo); guess |
| 6 | llama.cpp PR #31748 "sycl: large register file flash_attn_tile" (clemenswasser), +17 lines in `fattn-tile.hpp` | `flash_attn_tile<256,256,2,2>` spills 10.6 KB per thread at 128 registers | Prefill only: pp512 kernel time 648 to 554 ms (-14 %, unitrace, author). Decode nil. Needs the `-doubleGRF` build flag (`research/intel-kernels.md` section 2), which changes every kernel in the build | S | MIT | SYCL, direct | measured by author on Arc |
| 7 | OpenVINO INT4 KV cache, per-token values and per-channel keys (`src/plugins/intel_gpu/docs/blog/int4_kv_cache_support_in_2026_2.md`, OpenVINO 2026.2) | KV bytes per token at long context | Blog, Llama-3.1-8B on iGPU B390, decode 16k: INT4 57.9 vs INT8 60.7 ms/token (1.05x), vs FP16 68.3 (1.18x); 34k INT4 vs INT8 1.07x. Our 27B f16 KV is 8 GiB at 128K (`research/OMLX-SSD-KV.md:58`), so the gain over q8 is about 5 %; the win is memory | M (our KV types exist as q4_0; the new part is the per-channel key scheme, which is a quality gain) | Apache-2.0 | SYCL, algorithm only | measured by OpenVINO on B390 iGPU and B580 KV sizes, not on B50 |
| 8 | OpenVINO `sdpa_micro` Xe2 tile table (`src/plugins/intel_gpu/src/graph/impls/ocl_v2/sdpa/sdpa_gen_micro.cpp:439-443`, e.g. `xe2_q_h64_s128 = {16,64,16,32,8,1,4,2}`) | Subgroup tile sizes picked per head dim and per sequence length | Unknown. Idea only: choose the decode and verify tile per context length, as #31968 does. Guess | S to read; M to use (the micro-kernel generator is not portable, only the table idea) | Apache-2.0 | OpenCL micro-kernels, not portable | table only, no numbers in the file |
| 9 | llama.cpp PR #30641 "vulkan: q8/q4 KV on the Intel-Xe FA decode kernel" (elvinw-intel), phase-1/phase-2 split decode | Author saw a "diminishing decode rate" with quantized KV on Vulkan/B70; SYCL did not show it | Not for SYCL as is. Idea: check our `fattn-vec.hpp` for q4/q8 KV with split-K on Xe. Unmeasured for SYCL | M (GLSL to SYCL) | MIT | Vulkan; idea only | author report on B70; no numbers in the text I read |
| 10 | llama.cpp PR #31428 "Improve Grouped XMX GEMM by avoiding SLM staging" (cwriter), follow-up to #30156 (merged 2026-11-10) | Grouped XMX GEMM staged weights through SLM with barriers | MoE prefill only, not decode. A follow-up to PORT-CANDIDATES row 5 | M (rebase after #30156 lands in our fork) | MIT | SYCL, direct | PR text; numbers not read in full |

### Not new, or not applicable (one line each)

- IPEX-LLM: archived; already in `research/intel-kernels.md` section 6.
- XeTLA (intel/xetla): archived 2024-12-18. No maintained source to port.
- oneDNN Q4_0 u4 path (llama.cpp #31993, open): Q4_0 only. Our 27B is UD-Q4_K_XL and Flash-Next is IQ3_XXS.
- OpenVINO `dynamic_quantize` (int8 activations for DPAS): llama.cpp already quantizes src1 to q8_1 for mmvq. Assumed, not grepped in our fork.
- OpenVINO L0 record/replay (`docs/gpu_record_replay.md`, `OV_GPU_RECORD_REPLAY`): the same idea as the SYCL-graph row in `research/STRATA-DENSE-MULTIGPU.md`. It also says XMX (immad) devices run an in-order queue with `SyncMethods::none` (`docs/gpu_kernel_synchronization.md:31-36`). Check that our decode queue has no event waits between kernels.
- Level Zero copy-offload hint (`ZE_COMMAND_QUEUE_FLAG_COPY_OFFLOAD_HINT` / `ZE_COMMAND_LIST_FLAG_COPY_OFFLOAD_HINT`, `ze_api.h:3584, 4014`): we already use a copy-group queue (`strata/sycl/src/core/copy_queue.cpp:111`). The hint is untested; fold it into row 2.
- OpenVINO ternocl int2 docs and the ACTIVATIONS_SCALE_FACTOR blog: ternary weights and FP16 overflow fixes, not decode speed.

### Method notes and limits

- Ranking: gain divided by port cost, with cheap measurable items first. Rows 1, 3 and 4 are the cheapest to test on our box, but each needs a GPU run, so they wait for owner approval. Row 2 needs no GPU and can be tested on the current host with the existing page-cache protocol.
- Row 2 overlaps the li62 moeio section above (llama.cpp #31469 `--moe-direct-io`, the page-cache control). Read that section first; row 2 here is only the Level Zero / pinned-buffer variant of the same idea.
- Row 5: check `fattn-dpas` for KV reuse across n>1 before porting anything.
- Every measured number above is the PR author's, on B70 (G31) or B580/B390. None was reproduced; B50 (G21) is a different die with about 224 GB/s vendor bandwidth (`research/measured.md:159`).

## li62 other engines and decode techniques (b50-haiku-engines, 2026-11-13)

Read-only. Shallow clones (source only, not run) in `~/noevia-work/research-src/{quest,shadowkv,sequoia,llamafile,magicpig}/`. Licence and HEAD from `gh api` (2026-11-13). Skipped anything already in this file: EAGLE/DFlash/Medusa/lookahead/ngram, tree verify (li58 spec row 5), TEAL/CATS/PowerInfer, KTransformers deferral, LMCache/Mooncake/SGLang radix, MoE-Lightning, oMLX SSD KV, EXL3 (`vendor/exl3xpu`, `research/kernels-arch.md:112`).

**Context that changes the ranking.** KV is small at our practical contexts. The 27B slot-save run measured 81 KB/token (ITERATIONS 2026-11-13 18:45Z, li55 (2)). `research/measured.md:60` says ~30 KB/token (model not named there). Either way, 32K is about 1-2.6 GB, so KV offload and KV selection pay only beyond about 64-128K. Hybrid DeltaNet state cannot shift (li55 (3)), which rules out pure window eviction on the 27B.

### Ranked table (expected gain per effort; gains are guesses unless marked)

| rank | project / paper (pin) | problem it solves | gain for our two models | port cost | licence | Intel fit | evidence |
|---|---|---|---|---|---|---|---|
| 1 | **Sequoia tree-shape planner**: DP over (budget, depth, branch) on per-rank acceptance (`Infini-AI-Lab/Sequoia@0ff3ff7`, `tree_search.py:19-65`; arXiv 2402.12374) | Picks a static draft tree that maximises expected accepted tokens per verify, instead of a fixed chain | 27B: verify of 3-4 tokens costs little more than 1 when bandwidth-bound, so a better tree shape is nearly free tok/s. Guess +10-25 % if per-rank acceptance is far from flat. Needs li58 spec row 5 (tree verify) first. Flash-Next: verify unions 16→27 experts per layer (ITERATIONS:94), so gain is smaller there | S: offline Python/C++ DP to a table. Then reads per-rank MTP acceptance from our logs | **none on GitHub** (no LICENSE key): idea only; reimplement the DP from the paper | Fully portable (CPU planner) | Guess. Measure per-rank MTP acceptance first from existing MTP run logs (not checked which exist), no GPU needed |
| 2 | **Quest** query-aware page selection (`mit-han-lab/Quest@01c1623`, `quest/quest/ops/csrc/topk.cu`, `quest/utils/controller.py:19,112`, `models/QuestAttention.py:143-155`; ICML 2024) | Keeps per-page min/max key summaries, bounds q·k per page, attends only top-k pages | Only over long context (>16K). Matters most when KV is in host RAM (Flash-Next SSD/RAM path, 27B CPU layers): fewer bytes cross the bus. At 4K it is ~0 | M: page-summary kernel, top-k, sparse flash-attn variant in SYCL | MIT | Good: plain kernels, no tensor cores, no CUDA-only features needed | Paper claims; not measured here (guess for us) |
| 3 | **ShadowKV** (`bytedance/ShadowKV@e51904c`: `models/kv_cache.py:195-214` SVD of pre-RoPE K, rank 160 of 1024; `:225-260` 8-token landmarks + outlier chunks; `:294` top-`select_sets` chunks, budget 896; `models/base.py:158` V gathered "hidden by CPU offloading time"; ICML 2025) | KV offload without quantisation (owner rule): low-rank K stays on GPU, V goes to pinned host RAM, only selected chunks are fetched | 27B at 128K: KV ~10 GB at 81 KB/token. Freeing it puts ~4 more dense layers on GPU, ≈ -10 ms of the ~47 ms step at 2.55 ms per CPU layer (ITERATIONS 042a). Guess +20-25 % at 128K, ~0 at 4K. The overlap idea (gather V on a side stream during the previous layer) is the transferable part | L: the SVD per layer on 128K×1024 is expensive (`torch.svd`); needs offline or CPU-side SVD and a SYCL gather path | Apache-2.0 | Partial: SYCL gather and async copy are fine. SVD must run offline or in CPU Rust | Authors' numbers only; not measured here |
| 4 | **SnapKV** (`FasterDecoding/SnapKV@e216ddc`, Apache-2.0; arXiv 2404.14469). Not cloned | After prefill, keeps only the prefix KV that the last window of queries attends to, per head | Long prompts only: smaller KV after prefill, so faster decode only through KV size. Prefill cost unchanged. Quality risk on retrieval tasks | S-M: top-k + pooling, no new kernel | Apache-2.0 | Portable (selection on CPU or GPU, gather in SYCL) | Paper claims; not read in source (guess) |
| 5 | **InfiniGen** (arXiv 2406.19707; repo not found: `gh api snu-comnet/InfiniGen` returned 404) | Predicts the next layer's important KV rows with the current layer's query, prefetches only those from host RAM | Same niche as ShadowKV, with the overlap built in: prefetch hides under the current layer's GPU work. Only helps when KV is in RAM | M-L: async copy queue plus a speculative attention pass | **unknown** (no repo located): idea only | Portable in principle (needs a SYCL async copy queue) | Paper claims (guess for us) |
| 6 | **MagicPIG** (`Infini-AI-Lab/MagicPIG@ac9aa36`, v0.2 branch; `magicpig` clone; ICLR 2025 spotlight; arXiv 2410.16179) | LSH sampling: attention over offloaded KV runs on the CPU while the GPU runs the rest of the layer | Probably negative here. The CPU is already busy with expert reads (Flash-Next) and CPU layers (27B). Only useful if KV lives in RAM and the CPU is idle | L | Apache-2.0 | CPU AVX2 Rust is possible, but the CPU is the bottleneck. Not portable as is (CUDA kernels) | Paper claims; no CPU-idle evidence on our box. Guess: low |
| 7 | **llamafile IQK MoE mixmul, IQ3_XXS** (`Mozilla-Ocho/llamafile@334e664`: `llamafile/iqk_mul_mat.inc:220` `iqk_mul_mat_moe`, `:2396` `DequantizerIQ3XXS`, `iqk_mul_mat_amd_avx2.cpp`; header Apache-2.0, Iwan Kawrakow) | AVX2 tiled MoE mat-mul for 2-8 token columns | Flash-Next verify windows (2-4 tokens, union of experts) on CPU experts. **Our fork already has a tiled IQ3_XXS path** (`engine/llama-unsloth/ggml/src/ggml-cpu/tiled/tiled.cpp:381-406`), so the gain is only if iqk is faster. Unknown | S as a benchmark, M to port | Apache-2.0 (file header; repo reports NOASSERTION) | Portable (AVX2 CPU) | Not measured. A/B on our CPU at n=1..4 would settle it |
| 8 | **Hydra** heads (`zankner/Hydra@3f39fbd`, Apache-2.0; arXiv 2402.05109) | Sequentially dependent draft heads trained by distillation | Needs a trained head per target. Our native MTP head is already sequential. Low | L (training; no weights downloaded here) | Apache-2.0 | Portable (small matmuls) | None measured |
| 9 | **ReDrafter** (`apple/ml-recurrent-drafter@0ae66cb`, Apache-2.0, pushed 2026-09-11; arXiv 2403.09919) | RNN drafter plus beam-search candidates, verified with tree attention | Needs training. Paper claims are on other models. Low | L | Apache-2.0 | Portable in principle; reference code targets MLX/PyTorch | Paper claims only |
| 10 | **H2O** heavy-hitter eviction (`FMInference/H2O@ac75c2a`; NeurIPS 2023) | Keeps KV rows with the largest accumulated attention | Quality loss like StreamingLLM. Not for the 27B (DeltaNet state, li55 (3)). Low | M: score accumulation inside flash-attn | **none on GitHub**: idea only | Portable, but needs a kernel change | Paper claims only |
| 11 | **StreamingLLM** sinks + window (`mit-han-lab/streaming-llm@2e50426`, MIT) | Bounded KV for endless streams | Already largely in llama.cpp (context shift, `--keep`). Not checked in our fork. Breaks on hybrid DeltaNet layers (li55 (3)). Low | S | MIT | Portable | Known behaviour; not measured here |
| 12 | **FlexGen** zig-zag offload schedule (`FMInference/FlexGen@004ffef`, Apache-2.0) | Throughput-oriented offload of weights and KV at large batch | ~0 at batch 1, which is our case. Our SSD expert tier already covers weight offload | M | Apache-2.0 | Portable in principle | None |
| 13 | **FlashInfer** (`flashinfer-ai/flashinfer@545d9e9`, Apache-2.0, pushed 2026-11-13): plan/run split, cascade attention for shared prefixes | Serving-side attention kernels | Cascade attention helps several sessions with one prefix; not single-user decode. Low | Not portable (CUDA/Triton) | Apache-2.0 | **Not portable** (no SYCL). Ideas only | Not cloned. README level (guess) |
| 14 | **MLC-LLM** (`mlc-ai/mlc-llm@44fd06d`, Apache-2.0): TVM compiler | Compiled multi-backend LLM serving | No benefit for our fixed GGUF path | Not portable | Apache-2.0 | **Not portable** as far as I know (backends: CUDA, Metal, Vulkan, OpenCL, WebGPU; **guess, not checked in source**) | Not cloned |

### Left out (one line each)

- ExLlamaV3 (`turboderp-org/exllamav3@bd1f519`, MIT): EXL3 is already in `vendor/exl3xpu` and `research/kernels-arch.md:112`.
- LightLLM (`ModelTC/lightllm@376b242`, Apache-2.0): multi-request scheduler; no single-user decode gain.
- Aphrodite (AGPL-3.0): idea only, not read.
- SpecInfer (FlexFlow, Apache-2.0): tree verify, same mechanism as li58 spec row 5.
- candle, mistral.rs, llamafile tinyBLAS dense sgemm: already in PORT-CANDIDATES (candle/mistral.rs rows; sgemm is float-only in our fork, so not relevant to the IQ3_XXS path).

### Answers and limits

- **CPU-GPU overlap in single-user decode.** The usable pattern is ShadowKV's: gather from host memory on a side stream while the GPU runs the previous layer (`shadowkv/models/base.py:158`). Our own measurement says dense CPU layers do not overlap (serial sched, ITERATIONS 042a, and line 225 estimate +2.4-4.3 ms per CPU layer). Fixing that is worth more than any KV trick at our current contexts.
- **Order of work.** Rank 1 needs no GPU: it is per-rank acceptance statistics from logs we already have, then an offline DP. Ranks 2-3 only pay above about 64K context. Check our real context mix before porting either.
- **Not measured.** Nothing here was run on the B50s. Every gain above is a guess or a paper claim, and no model was downloaded.

## li77 tooling + dead ends (lead 05:26Z, post-demo)
| item | what | licence | verdict |
|---|---|---|---|
| SYCLomatic (github.com/oneapi-src/SYCLomatic) | CUDA -> SYCL first-draft port tool (dpct); use it for CUDA kernels we port (e.g. MoE/attention kernels), then hand-tune | Apache-2.0 with LLVM exception | tooling: adopt for ports |
| Intel oneAPI GPU optimization guide (2025-2) | reference for sub-group sizes, SLM, large-GRF, load vectorisation on Xe2 (the BF16 ncols GEMV, branch bf16nc, follows it) | docs | reference |
| SSD -> GPU direct DMA / GPUDirect Storage | no p2pmem in xe, no mainline NVMe -> dma-buf route, seccomp blocks io_uring in our containers, pread already 4.0-4.3 of 4.45 GB/s | n/a | **DEAD END**; SSD work = fewer expert misses / prefetch, larger sequential reads, a parallel second SSD read |
