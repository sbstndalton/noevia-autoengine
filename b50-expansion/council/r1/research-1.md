# Council r1, quick researcher 1: other engines and papers

Scope: vLLM, SGLang, ik_llama, mistral.rs, IPEX-LLM, OpenVINO, recent arXiv. Read-only; no GPU, no edits outside council/r1.
Method and limits: 6 web searches. Everything below comes from search-result summaries, not from reading the full PRs or papers. I read no source and ran no code. Claims marked (unverified) need a read before any port. r0/VERIFIED-PLAN.md did not exist. I skimmed BACKLOG-ENGINE.md and grepped INTEGRATION-PLAN/ITERATIONS/DESIGN/PORT-CANDIDATES, so I skipped what they already cover or reject: KTransformers AMX (CPU has no AMX), MoE-Infinity, HOBBIT, AdapMoE, EAGLE, Medusa, TEAL, OpenVINO/IPEX (DESIGN), io_uring, SSD striping, SYCL graph replay.
Nothing new was found for vLLM, SGLang (beyond KTransformers), mistral.rs, OpenVINO or IPEX-LLM on Xe2/MoE offload; none of the searches returned a relevant hit, and I did not dig further.

## 1. ik_llama.cpp "graph" split mode (multi-GPU), PRs 1022 / 1183
- Source: https://github.com/ikawrakow/ik_llama.cpp (PR 1183: https://github.com/ikawrakow/ik_llama.cpp/pull/1183). Licence: MIT.
- Gives: about +10-13 % long-context token generation on 2-4 GPUs (GLM-4.5-family, 64K context) by running layers as a split graph with fewer sync points. Fits the 27B on 2x B50 at long context.
- Caveats: reported not to help with a quantized KV cache; reports of bad output with partial offload. Overlaps in goal with our b50-link allreduce and S2.1/S2.5, so check what they already remove first.
- Port: hard (CUDA/ggml-graph level; our fork is SYCL). Read the PR for the scheduling idea only. The benefit is unverified for 2 GPUs over PCIe.

## 2. SYCL multi-column MMVQ with XMX (DPAS) for reordered K-quant / Q8_0, llama.cpp PR 21845 (merged 2026-06-05)
- Source: https://github.com/ggml-org/llama.cpp/pull/21845 ; related issue https://github.com/ggml-org/llama.cpp/issues/21517. Licence: MIT.
- Gives: batched-column (draft/verify rows) mat-vec on the XMX engines, controlled by GGML_SYCL_XMX_MAX_COLS. A third-party blog claims up to +45 % speculative decoding on Arc (unverified). Issue 21517 says IQ4_NL ran ~4x slower than Q4_0 at equal size; this is the already-listed U1/P15 gap.
- Check first: our IQ4NL_NCOLS=1 and the #31528 successor may already cover the same idea. Diff our kernel against this PR for the XMX int8 path and its column cap before porting.
- The PR excludes IQ types other than IQ4_XS, so IQ3_XXS (Flash-Next experts) would need our own kernel. Port: medium for IQ4_XS/IQ4_NL (extends U1), hard for IQ3.

## 3. SP-MoE: speculative decoding with draft-driven expert prefetch, arXiv 2510.10302
- Source: https://arxiv.org/html/2510.10302v2 . Licence: paper only; code licence not checked (assume unusable until confirmed).
- Gives: 1.07-3.5x TPOT over offload baselines, reported across several models. The idea is to use the draft pass's routing to prefetch the target's experts for the verify batch. Our SSD notes say only a router-based next-layer predictor is a promising prefetch, and we already have an MTP head. Drafting before verify gives early routing signal, which could prefetch the union (16-27 experts/layer at 2-4 rows).
- Port: medium (we own the scheduler; the idea is small). Needs our own implementation, with quality neutral since only I/O order changes.

## 4. DraftExpert: expansion-aware self-speculative decoding for offloaded MoE, arXiv 2607.24434
- Source: https://www.alphaxiv.org/abs/2607.24434v1 . Licence: unknown.
- Gives: +1.45x average decode on small MoE, 84-87 % draft acceptance, 86-88 % prefetch hit rate. It addresses the same cost our verify batch pays: each extra row pulls extra experts (union growth). Its choice of draft length/shape under expert expansion would feed S1.5/S2.4 (confidence-scheduled draft length), which are already planned.
- Port: medium-hard, and the results are on tiny models (DeepSeek-V2-Lite, Moonlight-16B), so transfer to Qwen3.8-Flash-Next is unverified. Read for the draft-length policy only.

## 5. KTransformers kt-kernel AVX2 CPU backend (2026-03) and frequency-based expert placement
- Source: https://github.com/kvcache-ai/ktransformers , https://lmsys.org/blog/2025-10-22-KTransformers . Licence: Apache-2.0.
- Gives: our plan rejected the AMX kernels because the CPU is AVX2-only. A 2026 AVX2 backend now exists, so the rejection may be stale for CPU expert compute (the CPU pass is the bottleneck for Flash-Next at ncm42). Also its "frequency" placement (keep most-activated experts on GPU) matches our hot-expert pin work (S1.2). Expert Deferral is already S1.6.
- Port: hard. kt-kernel works on its own int4 formats, not GGUF IQ3_XXS, so it is a reference only. A first step is to compare its AVX2 expert GEMV against ggml-cpu IQ3_XXS in a micro-benchmark. Check that "no new quant" applies (an int4 repack is a conversion and needs a download or a re-quantization; quality change unverified).

## 6. Fused gate+up expert kernel (traffic reduction), arXiv 2605.23911
- Source: https://arxiv.org/pdf/2605.23911 . Licence: unknown (Triton).
- Gives: about 35 % less memory traffic by fusing the gate and up projections in one pass over the activations. For GPU-resident experts on Flash-Next prefill and the 27B this would give a bandwidth cut. Check whether the fork already fuses up+gate (S1.7 / #29245-#30156 grouped GEMM path, which is P11).
- Port: medium; a clean-room SYCL kernel is needed. Gain is unverified against our measured per-op profile (the skeptic list wants that profile first).

## 7. ik_llama Hadamard K/V-cache transform (PRs 1033, 1034, 1527)
- Source: https://github.com/ikawrakow/ik_llama.cpp . Licence: MIT.
- Gives: lets the KV cache sit at lower precision (below Q6_0, e.g. q4_0) at better quality, so memory and long-context bandwidth drop. This is a quality aid, not a speed-up by itself. The plan rules out KV quantisation "before every offload"; it needs a bit-identical or KL gate, so it is a post-demo item at best.
- Port: medium (a rotation applied to Q/K around the cache write/read; cheap on the GPU). Quality risk is real and would need the Opus-q gate.

## 8. Not worth porting (checked, so nobody repeats it)
- TriMoE (https://arxiv.org/abs/2603.01058): needs AMX and DIMM-NDP hardware; we have neither.
- MoBiLE (https://arxiv.org/abs/2510.12357) and similar "fewer experts for unimportant tokens": lossy, which breaks the no-quality-loss rule.
- SpecMoE (https://www.alphaxiv.org/abs/2604.10152) and 2512.16473 (async expert fetch to GPU): overlap with S1.6 and the GPU LRU idea (#27861) already in the backlog; nothing new that I could see from the summaries.

## Ranking (my view, impact per effort)
1. #3 SP-MoE draft-driven prefetch (small change, uses our MTP head, quality neutral).
2. #2 XMX multi-column MMVQ diff against IQ4NL_NCOLS (finish U1 for IQ4_XS).
3. #6 fused gate+up, after the per-op profile confirms the traffic share.
4. #1 graph split ideas for the 27B at long context.
Unverified and low priority: #5, #7, #4.
