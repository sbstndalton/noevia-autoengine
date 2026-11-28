# Council r5, quick researcher 1 (Sonnet): other engines and papers
2026-11-14. Method: 6 web searches plus 2 page-fetch agents. Page reads covered the abstracts and HTML of the arXiv papers (the two long ones came back truncated). Nothing was benchmarked.
Checked against: r4 VERIFIED-PLAN, council r2/r3/r4 research notes, PORT-CANDIDATES.md, BACKLOG-ENGINE.md, ITERATIONS.md headers (grep for names; I did not read every row).

**Honest summary:** the engine already tracks upstream SYCL closely (r3 research-1 said so; #24452 Q4_K/Q5_K/Q6_K MoE reorder, #29809, stream-loading prefill (OSDI'26 2606.10493), DALI (2602.03495), ik graph split, HOBBIT, ExpertFlow are all in earlier notes and are NOT repeated here). Almost every 2026 offload paper targets CUDA + PCIe-starved GPUs, so most ideas are already covered by our tier/cache work. Below are the few items I could not find in our notes. Most have a quality or hardware caveat. All papers carry the arXiv non-exclusive licence only and publish no code, so any use is a clean-room reimplementation of the idea (no code copied).

## 1. Exact-only subset of SPICE: CPU/GPU cost-model scheduler per expert miss
- Source: https://arxiv.org/abs/2608.21240 (ASP-DAC 2027). Licence: arXiv non-exclusive; code "will be available" at anonymous.4open.science, no licence stated.
- Idea: on every expert miss a scheduler picks between fetching the expert to the GPU and computing it on the CPU in parallel with GPU work, using confidence from a draft-aligned router predictor. Reported up to 3.12x TPOT vs AdapMoE on RTX 5090/4060/A800 (DeepSeek-V2-Lite, Qwen2-57B).
- DO NOT take: the low-rank surrogate (LoRE) substitution; it costs 2-4 points on GSM8K/HumanEval, which breaks "no quality loss".
- Gives us: a per-layer fetch-vs-compute-on-CPU choice for Flash-Next misses, with the exact CPU path (r3/r4 already group CPU experts; this adds the dynamic choice per miss using measured PCIe/DRAM cost). Our MTP head is already a draft whose routing could feed it.
- Port difficulty: medium-high (Rust planner for the rule, C++ hook behind a switch). Gain is unknown and likely small, since the prefetch hint (b50-prefetch) showed zero speed gain and fixed placement already puts hot experts on GPU. Treat as research only, after the CPU 3-row grouping (r4 opus-3 #2) lands.

## 2. Residual-based hot-expert prediction and workload-aware cache replacement (DALI parts not yet in notes)
- Source: https://arxiv.org/abs/2602.03495 (DALI). Licence: arXiv non-exclusive; built on KTransformers (Apache-2.0) but no DALI code released.
- Idea: predict next-layer high-workload experts from inter-layer residuals computed offline on a 1K-sequence calibration set; replace cache entries by temporal correlation of workload. Reported decode 1.3-4x and prefill 2-7.6x vs llama.cpp/KTransformers/HybriMoE on RTX 3090.
- Gives us: a better online hot set for the VRAM expert tier. r3 already lists DALI (greedy assignment); the residual predictor and replacement policy are the parts without an ITERATIONS row. Our backlog item P12 (windowed re-rank, S1.8) is the closest, so this is an alternative signal for the same slot. No weight change, no training, offline calibration only.
- Port difficulty: medium. Calibration + predictor in Rust (ae-plan), consumed as a placement list; no kernel work.
- Caveat: prefetch showed no gain on Flash-Next here, so measure the miss rate under the current hot-pin first. Only worth it if misses still cost more than ~5 % of decode.

## 3. Single expert graph with runtime-bound token list and weight address (EStream "expert virtualization")
- Source: https://arxiv.org/abs/2609.06551 . Licence: arXiv non-exclusive; no code.
- Idea: one compiled expert kernel serves every expert; routed tokens and weight address are bound at call time, so no padding, no per-expert shapes and no fallback; experts page in group by group through a fixed arena, loading hidden under compute. Reported 2.25-27x TTFT, 1.2-12x lower peak memory (mobile NPU, up to 46.7B).
- Gives us: for Flash-Next prefill, the arena + fixed-shape idea fits our Q2_0 grouped GEMM (r3 wave 1) and the stream-loading prefill: a fixed-size VRAM arena for streamed experts removes allocation churn and bounds memory (relevant for the 128K case where GPU1 is tight).
- Port difficulty: medium-high; it is a design pattern, not a kernel. Mobile numbers will not transfer. Only useful as a sizing/layout input to the r3 grouped-GEMM worker.

## 4. Learned-predictor-driven cross-layer prefetch scheduler (PreSched/AsyncIO)
- Source: https://arxiv.org/abs/2509.23638 (PreScope; page title "LayerScope"). Licence: arXiv non-exclusive; no code.
- Idea: a trained per-layer predictor plus a cost model deciding prefetch vs on-demand load per layer; async I/O decoupled from compute. Claims +141 % throughput, -74.6 % latency vs unnamed SOTA on "legacy servers" with multi-batch.
- Verdict: LOW value for us. Needs a trained predictor, targets multi-batch throughput (we are single-stream decode), and our own expert-prefetch hint already measured zero gain. Listed so nobody re-researches it.

## 5. Check-only: AMX CPU for cold experts (TriMoE)
- Source: https://arxiv.org/abs/2603.01058 . Licence: arXiv non-exclusive; no code.
- Idea: hot/warm/cold experts to GPU / AMX-CPU / DIMM-NDP, with prediction-driven relayout. Up to 2.83x (hardware unclear; NDP part is not buyable).
- Gives us: only if the MS02 CPU has AMX (I did not check; lscpu is outside my read scope and r4 opus-3 recorded CPU facts). If AMX-INT8/BF16 exists, a CPU path for the IQ-quantised cold experts would need dequant-to-BF16 first, which is memory-bound anyway, so I expect little. Port difficulty: high. Recommend skip unless r4 opus-3's lscpu shows AMX.

## 6. Component-aware self-speculation on hybrid models: do NOT pursue
- Source: https://arxiv.org/html/2605.01106 . Licence: arXiv non-exclusive (HTML page says perpetual non-exclusive).
- Finding: using the linear-attention (DeltaNet-like) sublayers as a free internal draft only works when layer composition allows it (Falcon-H1 acceptance ~0.37 at k=4; Qwen-style interleaving ~0.019). Qwen3.8 is Qwen-style, so this predicts a poor fit; our MTP head (+3.7-4.4 %) is the right drafter. Recorded as rejected so it is not retried.

## 7. Upstream watch items I could not verify (needs a diff read, not a web summary)
- A web summary (not primary) says SYCL PR #29809 (MXFP4 MoE reorder, ~+57-61 % prefill on Arc Pro B70, decode unchanged) merged; our notes already cite #29809 (R2-AUDITS, r3 research-1), so presumably handled.
- Web summary of a "speculative-decoding regression fix, +40-90 % TG on Arc, tagged MMVQ" (https://techyon.pages.dev/posts/psa-for-intel-arc-llamacpp-users-speculative-decoding-is-finally-worth-turning-on-merged-4090-speedup.html). Source quality is poor and vague. Suggest someone diff upstream ggml-sycl mmvq since our fork base for small-batch (2-4 column) verify windows; BACKLOG P15 (wide mat-vec for verify windows) may already be the same thing. Licence: llama.cpp MIT.
- Other engines (vLLM, SGLang, mistral.rs, IPEX-LLM archived Jan 2026, OpenVINO 2026.1 llama.cpp backend, ik_llama split-mode-graph): all appear in earlier notes (r4 research-1, INTEGRATION-PLAN, PORT-CANDIDATES). The search added only one fact: ik_llama's `-smgs` graph scheduling is auto-disabled with tensor overrides and has reported gibberish with partial MoE offload, which supports the earlier decision not to port it.

## Ranking
1. #2 (DALI hot-set signal) and #1 (exact fetch-or-compute rule): only after a miss-cost measurement shows misses are still >5 % of Flash-Next decode.
2. #3 as design input to the r3 Q2_0 grouped-GEMM worker.
3. #7 verify-window mat-vec diff (cheap to read, may already be done).
Nothing here is a clear large win; I would not queue GPU time for any of these before the above checks.
