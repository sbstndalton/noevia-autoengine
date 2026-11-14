# Council r2, quick researcher 1 (Sonnet): other engines and papers

Method and limits: 5 web searches plus 3 page fetches (OSDI'26 paper, DALI, Intel/vLLM Arc blog). I read no source code and ran nothing.
Papers: no code repo found for any of them, so every port is clean-room from the idea (licence = ideas only). Claims from search
summaries are marked (unverified). I read r1 VERIFIED-PLAN.md and r1/research-1.md first and skip everything there (ik graph split, XMX
multi-column MMVQ, SP-MoE, DraftExpert, KT AVX2, fused gate+up paper, Hadamard KV, TriMoE, MoBiLE) and what the tree already has.
Nothing new surfaced for SGLang, mistral.rs or OpenVINO. IPEX-LLM was archived by Intel on 2026-01-28 (unverified blog): a dead end.

## 1. Atomic-counter work queue + persistent kernel for MoE GEMM (Intel / vLLM Arc Pro B-series)
- Source: https://vllm.ai/blog/2025-11-11-intel-arc-pro-b (kernel repo not linked; Intel container list https://github.com/intel/ai-containers/blob/main/vllm/0.10.2-xpu.md). Licence: vLLM is Apache-2.0; no kernel source or licence was published on the page, so clean-room.
- What it gives: one persistent SYCL kernel, two work-groups per XeCore, each taking the next GEMM tile from an atomic counter instead of a static stride. The blog says static striding leaves gaps of up to 15 % of MoE GEMM time and reports >80 % of hardware capacity on the B60 (same Xe2 family as the B50). For us: GPU-resident Flash-Next experts (prefill grouped GEMM, plan P11/S1.7) and the 3-row verify window. Lossless: only the tile schedule changes, so the result is bit-identical if the K-loop order is kept.
- Port: medium. A SYCL kernel with an `atomic_ref` tile counter and a host-side tile table built from the expert counts. Check first on our per-op profile what share the MUL_MAT_ID gaps take (the 15 % is the vendor's own number).

## 2. Stream-loading prefill with a loader/model/unloader ring buffer (OSDI'26, arXiv 2606.10493)
- Source: https://arxiv.org/abs/2606.10493 (Tsinghua; no code found). Licence: paper only.
- What it gives: our r1 check found per-ubatch expert upload with a queue drain (llama-context.cpp:3799 ff.) and an unexplained 32-token TTFT cliff. The paper's scheme: three roles on separate streams linked by ON/OFF event pairs; the loader stages the next expert weights from host RAM into a GPU ring buffer ahead of use, the compute side waits on events (not a full synchronise), the unloader frees slots; nothing is copied back. Ring length 256 for short prompts, 2 (ping-pong) at long prompts. It reports up to 1,200 tok/s prefill on 2x RTX 5090 (their hardware; ours is PCIe-limited, so only the shape transfers). Lossless (data movement only).
- Port: medium. Our `tensor_set_async` from the mmap is already half of it; the missing piece is the event-pair handshake in place of ggml_backend_synchronize and a ring of expert slots. Gain is bounded by the upload share, which the r1 microbenchmark (opus-3) will size first.

## 3. Per-expert barriers on the CPU expert pass (same paper)
- Source: https://arxiv.org/abs/2606.10493. Licence: paper only.
- What it gives: GEMV sliced along the output dimension into tasks, experts spread evenly over cores, and per-expert barriers instead of global ones (two global barriers per MoE layer). The r1 verified plan confirmed our ggml-cpu MUL_MAT_ID gives each thread a fixed slice and ends at the slowest thread on a 8P+16E hybrid CPU with `-t 16` unpinned. Fine-grained tasks with work stealing (an atomic chunk counter, the CPU twin of finding 1) fix exactly that imbalance. The paper's AVX-512 FP8 kernel is not usable (our CPU is AVX2 only); the scheduling part is hardware-independent. Lossless if each output element keeps its own summation order.
- Port: medium, C++ scope (existing CPU kernel). Cheap variant first: chunk the row range into ~4-8x more pieces than threads and claim them from an atomic counter.

## 4. DALI residual-based next-layer prefetch + greedy CPU/GPU expert assignment (arXiv 2602.03495)
- Source: https://arxiv.org/abs/2602.03495 (built on KTransformers, Apache-2.0; DALI itself has no stated licence or repo). Licence: paper only.
- What it gives, three small parts, all lossless:
  (a) Residual prefetch: feed the current hidden state plus a layer-specific residual vector (computed offline on a calibration set) into the NEXT layer's router, take the top-k. This is a cheap alternative to the "router-based next-layer predictor" our SSD notes call the only promising prefetch. Our offline predictor catches 63 % vs 23 % for a fixed hot set; this could be compared or combined with it. Note the r1 finding: only ~58 MB/token comes from the SSD when warm, so the target is cold start and the 16 GB cache misses.
  (b) Greedy assignment per layer: sort experts by |t_gpu - t_cpu| and put each on the device with the lower cumulative latency, using warm-up profiled times. Matches our prefill split question (which experts stay on the CPU in an ncm layout).
  (c) Windowed workload score for GPU-resident replacement (our S1.8 windowed re-rank).
  Their gains (prefill 2.0x, decode 1.32x over HybriMoE) are on 30B-class MoE with an RTX 3090, so transfer is unverified.
- Port: (a) small-medium in the Rust planner plus one extra GEMV per layer on the host; (b) small, planner only; (c) already S1.8.

## 5. ik_llama.cpp interleaved ("_R4") run-time repack for CPU expert GEMV
- Source: https://github.com/ikawrakow/ik_llama.cpp (discussion https://github.com/ikawrakow/ik_llama.cpp/discussions/164; PR list incl. IQ3_K_R4 = PR 85 and AVX2 kernels). Licence: MIT.
- What it gives: ik_llama claims several times faster CPU prompt processing and faster MoE decode than mainline via row-interleaved quant layouts plus a fused MoE FFN (up+gate+down in one pass, so the activation is quantised once and stays in cache); the 1.9x MoE figure is a second-hand issue-tracker number (unverified). For us: CPU experts for Flash-Next (IQ3_XXS) on an AVX2-only CPU, where the CPU pass limits ncm42. A run-time repack of the already-loaded IQ3_XXS blocks is a re-layout, not a new quant, so the "no new quant" rule is not touched; summation order changes, so it is not bit-identical, only inside the A/A floor.
- Check first: whether mainline ggml-cpu's own AVX2 repack path (the Q4_0/IQ4_NL 4-/8-row `repack.cpp` family) already exists for IQ3_XXS in our fork. IQ3_XXS needs its own interleaved kernel either way.
- Port: hard (new AVX2 kernel + a load-time repack that must fit the page-cache/memory plan; repacked copies cost RAM unless done in place). It is the biggest possible win on the CPU side and the least certain.

## 6. Upstream MXFP4-MoE SYCL decode speed-up, llama.cpp PR #29809 (UNVERIFIED)
- Source: https://runaihome.com/blog/intel-arc-llama-cpp-2x-speed-optimization-2026/ (a blog; I could not confirm the PR number, date or content from GitHub). Licence: llama.cpp MIT.
- What it gives: the blog says a SYCL change merged 2026-10-10 roughly doubled decode for MXFP4 MoE models on Arc. We run IQ3_XXS/IQ4_*, not MXFP4, so the kernel is not a drop-in; the transferable part may be how it handles expert-indexed mat-vec (MUL_MAT_ID) on Xe, which is our Flash-Next GPU-expert path. Worth a 15-minute read of the actual PR and the ggml-sycl commit log between 2026-10-02 and 2026-10-18 for anything our fork (which tracks older upstream per the backlog's #31xxx numbers) lacks, e.g. `git log` of the fork against upstream master for ggml-sycl/mmvq.cpp.
- Port: unknown until read; likely small if it is a rebase/cherry-pick of an indexed-kernel tweak.

## 7. HybriMoE: dynamic intra-layer CPU/GPU scheduling and score-aware cache (arXiv 2504.05897)
- Source: https://www.themoonlight.io/review/hybrimoe-hybrid-cpu-gpu-scheduling-and-cache-management-for-efficient-moe-inference (summary only; I did not fetch the paper; the arXiv id is from memory, unverified). Built on KTransformers (Apache-2.0). Licence: paper only.
- What it gives: reports 1.33x prefill and 1.70x decode over the earlier hybrid frameworks. Its idea that is not in DALI or our plan: while the GPU computes the experts already resident, the CPU starts on the missed experts of the SAME layer at once (and the heaviest-loaded expert runs wherever finishes first), instead of copy-then-compute. For a layer with cold misses this overlaps the host expert GEMV with the GPU hit GEMV. We probably do this already for ncm layers (CPU experts run alongside GPU); check whether misses of a normally-GPU layer are fetched or computed in place.
- Port: medium-hard (scheduler in the ggml backend scheduler); lower priority than 1-3.

## Not worth chasing (checked here)
- GDN fused kernel (ggml `gated_delta_net`, PR 19504): already upstream; the end-to-end gain seen elsewhere is ~8 % and the r1 plan already put our GDN prefill share at 5 %.
- vLLM/llm-scaler for the 27B: TP allreduce goes through oneCCL; nothing in the sources describes a lower-latency allreduce than our b50-link. Not a port target.
- Vulkan vs SYCL on B-series: blogs conflict and are low quality; no kernel-level source. Skip.
- Cloud-grade FP8 AVX-512 kernels, dual-GPU DSLP, TriMoE: hardware we do not have.

## Ranking (gain per effort, lossless first)
1. Finding 3, chunked CPU expert scheduling (cheapest variant is a day of work, directly hits the confirmed static-split imbalance).
2. Finding 6, read PR #29809 and diff ggml-sycl against upstream (cheap, may give a free rebase).
3. Finding 2, ring-buffer expert streaming for prefill (after opus-3's upload microbenchmark sizes the share).
4. Finding 1, atomic-counter MoE GEMM on Xe2 (vendor says <= 15 %; needs our own per-op gap number).
5. Finding 4(a), residual prefetch predictor (compare with our 63 % predictor).
6. Finding 5 (largest ceiling, hardest), 7 (low priority).
