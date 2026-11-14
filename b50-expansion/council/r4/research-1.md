# Council r4, quick researcher 1 (Sonnet): other engines and papers

Method and limits: 6 web searches (search summaries only, no page fetches, no PR diffs) plus greps of the fork (`autoengine/engine/llama`),
ITERATIONS/BACKLOG/PORT-CANDIDATES and r3 research-1/2. Nothing run, no GPU. All upstream figures are single-contributor numbers on other
hardware (B70, RTX 5090) and are UNVERIFIED for B50. Excluded as already tried/in the fork/rejected: oneDNN SDPA FA, oneMKL FA (fattn-mkl.cpp),
llama-moe-cache.cpp with ClassLRU/CRF (#29887, in fork), GDN partial rollback, IQ4 reorder, #23142 / #24676 / #24452 (r3 items), grouped GEMM
(#29245/#30156/#31428), Sequoia/Quest/ShadowKV, SP-MoE, DraftExpert, SpecMoEOff, HybriMoE, DALI, ik graph split, TEAL (S5.5), Hadamard KV.
Nothing new from SGLang, vLLM (CUDA-only), mistral.rs, OpenVINO; IPEX-LLM is archived.

## 1. Multi-column int8-XMX mul_mat_vec_q for reordered K-quant / Q8_0 (llama.cpp PR #29864, release b11821)
- Source: https://newreleases.io/project/github/ggml-org/llama.cpp/release/b11821 (diff not read). Licence: MIT.
- Gives: 2-80 activation columns through ESIMD int8 DPAS plus a fused gate/up kernel. Release note: tg128 Q4_K_M +5.9 % on B70, PPL 5.2064 vs 5.2058
  (not bit-identical, so needs the quality gate). Target here: 27B MTP verify windows (3-4 rows, plan S2.3 "wide mat-vec") and Flash-Next
  verify of the GPU-resident part. Check first: our IQ4 reorder worker (b50-dense) already has ESIMD (`esimd.hpp`) and `GGML_SYCL_IQ4NL_NCOLS`;
  this PR may be the K-quant/Q8_0 sibling of work done, and our 27B is IQ4_XS/IQ4_NL (not K-quant), so the direct gain may be small. Fused gate/up
  on IQ4_XS gave only +1.9 % already (r3 status 16:55Z).
- Port: medium (new ESIMD kernel per type; the kernel body is reusable if it is type-generic). Value: low-to-medium; read the diff before
  spending GPU minutes.

## 2. Mainline CPU execution of expert-cache misses (#30966, ~2026-11-07) and CRF-based miss selection (#31853)
- Source: https://www.developersdigest.tech/blog/llama-cpp-moe-offload-n-cpu-moe-vs-moe-cache-2026 (blog, secondhand; PR pages not opened).
  Licence: MIT.
- Gives: instead of uploading every missed expert over PCIe, run selected misses on the CPU. Our cache is the earlier #29887 port. The fork
  comments mention "experts computed on the CPU read zero slots", so part of this may exist; `grep misses` shows a miss list. Unverified whether our
  version picks CPU-vs-upload per miss. Candidate for Flash-Next decode when hot-pin/cache hit rate is < 100 % (the expert page-cache swings
  of 35 % in P8 suggest misses matter).
- Port: small-medium (C++ in llama-moe-cache.cpp and the graph; behind a flag). Check first: diff our moe-cache against upstream #30966/#31853.

## 3. Speculating Experts: predict future routing from internal representations (arXiv 2603.19289, Mar 2026)
- Source: https://www.alphaxiv.org/abs/2603.19289. Licence: paper (idea only; reimplementation clean).
- Gives: claims CPU-to-GPU transfer is 84-88 % of TPOT for Qwen3-30B-A3B on an A6000 and that routing for layer L+k is predictable from layer L's hidden state.
  CAUTION: our own history-based predictor was dropped (<1 %), and the prefetch hint gave no measurable speed (status 16:55Z). This one uses the
  current-token hidden state (a gate-on-previous-layer-input), not history; `nextmix` unfused was closed in plan §1 as similar. Probably already covered by the closed
  "nextmix" item; list only so the council does not re-propose without reading why nextmix failed.
- Port: medium; expected value low given measurements.

## 4. Chunked WY/UT-form Gated DeltaNet prefill (FLA kernel fusion; FlashQLA, TileLang; arXiv 2607.16831)
- Sources: https://arxiv.org/pdf/2607.16831, https://alibabacloud.com/blog/flashqla-cp-bwd-friendly-fused-linear-attention-kernels-for-gdn_603084,
  https://hypnopump.github.io/blog/accelerating-gdn-inference . Licence: FlashQLA is QwenLM (check repo, likely Apache-2.0; I did not open it); papers are ideas only.
- Gives: fusing kkt + triangular solve + WY into one kernel is reported 1.15x-1.40x on the GDN forward at short sequence on NVIDIA; FlashQLA 2-3x on Hopper.
  Both our models are hybrid GDN (Qwen3.8 family). Our `gated_delta_net.cpp` exists; whether its prefill path is chunked or sequential per token
  is not known to me (not read). If it is sequential/naive in prefill, this could be a real prefill gain at all context lengths and also helps
  27B 128K prefill. No profile row of GDN share in prefill was found in the docs I read. Check first: GDN share of prefill time from the existing per-op profile.
- Port: medium-hard (new SYCL kernels with joint_matrix/ESIMD; triangular inverse via Neumann series, which also fits item 5).

## 5. Multiplication-only matrix-inverse approximation for quantized GDN (ICML 2026)
- Source: https://icml.cc/virtual/2026/75243. Licence: paper (idea only).
- Gives: replaces the forward-substitution (I+A)^-1 in the chunked GDN with a few matmuls (Neumann/doubling), friendly to XMX; claimed good enough for
  quantized models (quality claim unverified, needs our G2 gate and KL).
- Port: depends on item 4; small once a chunked kernel exists. Pair with item 4 only.

## 6. oneDNN / XMX flash-attention scale at long context: check our `GGML_SYCL_FA_ONEDNN_MAX_KV` ceiling against upstream's gain at 80K
- Source: https://newreleases.io/project/github/ggml-org/llama.cpp/release/b10016 (note: F16 FA via oneDNN XMX, pp +21 % at 512, x4.26 at 80K on B70
  vs old fa=1 path); https://github.com/ggml-org/llama.cpp/issues/21517 for the context. Licence: MIT.
- Gives: nothing new if our fork already uses the oneDNN path at the context in use (r3 says it does) -- list as a check: at 128K the fork has a MAX_KV
  guard; if 27B 128K prefill falls back to the old path above that limit, raising it (with the VRAM cost of partitions) would be the cheapest long-context
  prefill win. 27B attention is 38 % of decode at 128K (status 14:25Z) and decode attention is a separate kernel; this is prefill only.
- Port: tiny (env/limit); gate: PPL and an op test at the new KV.

## 7. Prompt-lookup/n-gram drafting variants, ik_llama-style "recent-token suffix" with verification of 3-4 tokens
- Not new (plan S3.1/S3.2, ngram-mod, #29548 periodic-text issue). Listed only to confirm there is no new engine (vLLM/SGLang suffix decoding, ik) that
  beats it for our verify window; no action.

## 8. ik_llama.cpp fused MoE + interleaved _R4/_R8 quants (CPU side of Flash-Next's CPU experts)
- Source: https://github.com/ikawrakow/ik_llama.cpp (claim of ~1.9x MoE speedups relayed in https://github.com/ggml-org/llama.cpp/issues/19480, unverified).
  Licence: MIT. r3 research excluded "ik _R4"; kept here only because the hybrid CPU path (n_cpu_moe 42) is our decode bottleneck. Nothing new beyond
  r3; skip unless r3's CPU-side items were all closed.

## Bottom line
Best to read before spending GPU time: item 4 (GDN prefill kernel; the only genuinely new engine-wide lever, but need to confirm our GDN prefill is not
already chunked) and item 2 (diff of our moe-cache vs upstream #30966/#31853). Item 1 probably small on IQ4. Items 3, 7, 8 are mostly closed.
Cheap checks: item 6. All claims secondhand from search summaries; no source page or diff was opened.
