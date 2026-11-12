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
