# Upstream digest (since 2026-12-01, generated 2026-12-01 20:02Z; 32 new, 49 total)

Triage rule (owner): for each NEW item that could help our B50 speed work (SYCL kernels, MTP/speculative, MoE/expert cache, KV, quant reorder, Level Zero/IGC/oneDNN, new engines' tricks), decide quickly: try it (build on N5, 49152-token screen, token parity), adopt if it helps, record the verdict in UPSTREAM-LOG.md.

## NEW
- 2026-12-01 [llama.cpp release] b12903 https://github.com/ggml-org/llama.cpp/releases/tag/b12903
- 2026-12-01 [llama.cpp release] b12902 https://github.com/ggml-org/llama.cpp/releases/tag/b12902
- 2026-12-01 [llama.cpp release] b12900 https://github.com/ggml-org/llama.cpp/releases/tag/b12900
- 2026-12-01 [engine rizagp/inferzero] before-after: ARC_INK_CTRL_TILE re-measured on today's defaults (pp512 +22 %, pp4096 +18 %) https://github.com/rizagp/inferzero/commit/5b9d3c8cf5b6d95b842c46ad6c21aa43f256c4d2
- 2026-12-01 [engine rizagp/inferzero] before-after / CHANGELOG: the merge's spacing and the controller row's memory line https://github.com/rizagp/inferzero/commit/ba039ba1150f16f374cca111e6eb5c6eb12c13f1
- 2026-12-01 [engine rizagp/inferzero] Release notes 2026.12.01.03 https://github.com/rizagp/inferzero/commit/47905bbfb1c6e9bc4180221a5782cd0d71d884fb
- 2026-12-01 [engine rizagp/inferzero] Plan item 7: the eight -r branches done (seven merged, chunk-igpu not), Inkling pp512 67 -> ~126, pp4096 45 -> ~107 on the laptop https://github.com/rizagp/inferzero/commit/b7c27e1a885de942833cfda70876402b5e15f45d
- 2026-12-01 [engine rizagp/inferzero] Plan item 7: the NVFP4 conversion's design note, approved; its steps and the two questions for the user https://github.com/rizagp/inferzero/commit/4c39b466e8ea8410f2bd5b6f155a0123d977dddc
- 2026-12-01 [engine rizagp/inferzero] Plan item 7: bartowski's Inkling Q4_K_M runs and passes on the laptop https://github.com/rizagp/inferzero/commit/97239a9925832acfdf2cd140c351ffb763ee8370
- 2026-12-01 [engine rizagp/inferzero] Merge remote-tracking branch 'origin/main' into fix/ink-ctrl-gemm-r https://github.com/rizagp/inferzero/commit/29d835304b110049f44e1046ba7216b937a6b575
- 2026-12-01 [engine rizagp/inferzero] Merge fix/ink-ctrl-gemm-r (item 7): Inkling 2's loop controller update as a tiled product, on by default on integrated GPUs (ARC_INK_CTRL_TILE; =1 discrete); bit-identical (the same sums in the same order). Laptop: pp512 +17 %, pp4096 +9 % (measured before attn-pp's default); controller 19.7 -> 6.3 % of the prompt's GPU time; no spill (reviewed: explicit 16 x 16 local size, K <= 64 guarded) https://github.com/rizagp/inferzero/commit/bc70b95b6cd4284ffa97f14f0377062465ebbcc8
- 2026-12-01 [engine rizagp/inferzero] Merge fix/ink-attn-split-r (item 7, opt-in): Inkling 2's prompt attention as PS (ARC_INK_ATTN_PS) or QB (ARC_INK_ATTN_QB); PS fails 98 % at 2,048 tokens (97.9 %), QB at 480 (97.6 %), both slower than the default (reviewed) https://github.com/rizagp/inferzero/commit/a248a29e2ad9423a37d810ca57b0042ba65d14d4
- 2026-12-01 [engine rizagp/inferzero] Merge fix/ink-attn-pp-r (item 7): Inkling 2's prompt attention a sub-group per row and query head, on by default on integrated GPUs (ARC_INK_ATTN_PP; =1 discrete). Laptop: pp512 +26 %, pp4096 +82 %; KL against f32 at 480 tokens mean 0.00370 -> 0.00447, 98.1 %; at 2,048 tokens 0.00564 -> 0.00672, max 0.262 -> 0.626 (pos 1139), 98.2 -> 98.4 %; no spill (reviewed) https://github.com/rizagp/inferzero/commit/24bb4d4b1cb7517c2e1e9c983a8f355858bb9046
- 2026-12-01 [engine rizagp/inferzero] Merge fix/ctrl-row: ctrl-gemm's before-after row re-measured on 2026.12.01.03's defaults (pp512 +22 %, pp4096 +18 %) https://github.com/rizagp/inferzero/commit/c9efc90378e6fa591205d04b40fd3f9da70d26cd
- 2026-12-01 [engine rizagp/inferzero] Merge branch 'fix/ink-attn-pp-r' into fix/ink-attn-split-r https://github.com/rizagp/inferzero/commit/8a122e3c54d7ca5897a23c38105fdf851d41d905
- 2026-12-01 [engine rizagp/inferzero] ARC_INK_CTRL_TILE on by default on integrated GPUs (bit for bit; =0 off, =1 discrete too); before-after row and CHANGELOG https://github.com/rizagp/inferzero/commit/2a2fb8e7369bac5f13b743515bf974b2a12ba418
- 2026-12-01 [engine rizagp/inferzero] ARC_INK_ATTN_PS / QB: the comments say what was measured; before-after row and CHANGELOG entry (both opt-in) https://github.com/rizagp/inferzero/commit/18cd59d0911f16e2e4f3652fdd2770dc2e914a4f
- 2026-12-01 [engine rizagp/inferzero] ARC_INK_ATTN_PP: the length check in its before-after row (2,048 tokens, one chunk, against f32: within the rule) https://github.com/rizagp/inferzero/commit/474207a398336ed316af2a6eadd0b780647c1ce3
- 2026-12-01 [engine release rizagp/inferzero] 2026.12.01.03 2026.12.01.03 https://github.com/rizagp/inferzero/releases/tag/2026.12.01.03 | ## Inkling 2 Mini prompts about 2.4x faster on Core Ultra iGPUs  Measured on a Core Ultra 5 125H with unsloth's Inkling 2 Mini UD-IQ4_XS, against 2026.12.01.01:  | | before | now | |---|---|---| | 512-token prompt | 67 tok/s | ~126 tok/s | | 4,096-token prompt | 45 tok/s | ~107 tok/s | | generation 
- 2026-12-01 [engine release rizagp/inferzero] 2026.12.01.02 2026.12.01.02 https://github.com/rizagp/inferzero/releases/tag/2026.12.01.02 | ## The contributor kit works on Linux servers and containers; --ctx auto's memory line is right  Fixes from the first kit files on #117. No model's output changes.  - **The server's memory line shows what the loaded model really takes** (`memory (--ctx auto): ...`). On a Pro B60 it said "left -0.53 
- 2026-12-01 [engine jesdga95/basalt] community: Flash-Next NVFP4-DQ6_K on an RTX 5080 with an RTX 5070 peer (#1118) https://github.com/jesdga95/basalt/commit/c823b874b8bd12809d6db87b1f9d080505e539ed
- 2026-12-01 [engine jesdga95/basalt] community: Flash-Next NVFP4 on an RTX 5080 with an RTX 5070 peer, at c823b874 (#1120) https://github.com/jesdga95/basalt/commit/79ac7d86a62dfa9cf5f94b4fa3d773388db9dd5e
- 2026-12-01 [engine jesdga95/basalt] Merge pull request #1060 from florian862-art/pr/hy4flash-split-microbatch-pipeline https://github.com/jesdga95/basalt/commit/492e1e38fa6ea36ea9a742a574a08b3b36989d69
- 2026-12-01 [engine jesdga95/basalt] Merge pull request #1058 from killthrash/pr/ernie55-decode-spilled-deadlock https://github.com/jesdga95/basalt/commit/5d9b6a2a4452141c360b763691d2a5a369f470c0
- 2026-12-01 [engine jesdga95/basalt] Merge pull request #1057 from florian862-art/pr/ernie55-split-microbatch-pipeline https://github.com/jesdga95/basalt/commit/a6864f4639f800576c4bea46fdbc14db64a1a205
- 2026-12-01 [engine jesdga95/basalt] Merge pull request #1055 from florian862-art/pr/split-microbatch-pipeline https://github.com/jesdga95/basalt/commit/d51a512ef18fc813be21cc861800908c6d83c194
- 2026-12-01 [engine ikawrakow/ik_llama.cpp] refactor: move cache lookup and placement for llama-moe-cache (#3062) https://github.com/ikawrakow/ik_llama.cpp/commit/ebdd176eda24194c95de1bde525b6bf1445ba2ae
- 2026-12-01 [engine ikawrakow/ik_llama.cpp] mtmd: add Inkling 2 Mini vision support (#3028) https://github.com/ikawrakow/ik_llama.cpp/commit/02bc41b191f2dddbfa8697b507304408956fb6c5
- 2026-12-01 [engine ikawrakow/ik_llama.cpp] inkling2: use per-visit views of the expert weights in the loop (#3063) https://github.com/ikawrakow/ik_llama.cpp/commit/82a4fb94f717c30477234bdb036bbde8a45dad27
- 2026-12-01 [engine ikawrakow/ik_llama.cpp] Update AUTHORS https://github.com/ikawrakow/ik_llama.cpp/commit/aa4fb11b2090523c74e4caaed714b7eead6385d1
- 2026-12-01 [engine ikawrakow/ik_llama.cpp] Fix compiler warnings in newly added IQ3_XXS_R4 MMQ templates https://github.com/ikawrakow/ik_llama.cpp/commit/34ee028bce57af3d91b3c4d27cadcc77b1a40559
- 2026-12-01 [engine ikawrakow/ik_llama.cpp] CUDA: kernels for IQ3_S_R4, IQ2_S_R4 and IQ3_XXS_R4 (-rtr) (#3057) https://github.com/ikawrakow/ik_llama.cpp/commit/2fef2b90b68a1959e1d93ad08ec9d0646acf0144

## ALREADY SEEN
- 2026-12-01 [stack intel/llvm] nightly-2026-11-30 DPC++ daily 2026-11-30 https://github.com/intel/llvm/releases/tag/nightly-2026-11-30 | Daily build 2026-11-30
- 2026-12-01 [llama.cpp/src] qwen4exp : simplify the PLE conv graph (#33380) https://github.com/ggml-org/llama.cpp/commit/7dca4a8daa01d1c040332dddd2cd236eab494e86
- 2026-12-01 [llama.cpp/src] llama : budget graph nodes for KV cache rotation (#33382) https://github.com/ggml-org/llama.cpp/commit/713fee7fb05ceb2d5850dece2233019254da2055
- 2026-12-01 [llama.cpp/src] kv-cache : reuse SWA cells shared by several sequences once masked for all of them (#32309) https://github.com/ggml-org/llama.cpp/commit/ce94c097bc2e6d8023728ce9f85de8247264d8b7
- 2026-12-01 [llama.cpp/ggml/src/ggml-sycl] sycl: Add GDN Replay support (#32944) https://github.com/ggml-org/llama.cpp/commit/e89795bf78b5642f851d208c18e80de01eabbc3a
- 2026-12-01 [engine jesdga95/basalt] community: refresh the Inkling-2-Mini row for main at e967a2a5c (#1085) https://github.com/jesdga95/basalt/commit/b42a5cc5981dc716f99c990faf5d5f3e7911f718
- 2026-12-01 [engine jesdga95/basalt] Merge pull request #1088 from giveen/fix-311 https://github.com/jesdga95/basalt/commit/c4556f219e94d424a76711e65e528cc457949f45
- 2026-12-01 [engine jesdga95/basalt] Merge pull request #1087 from giveen/fix-945 https://github.com/jesdga95/basalt/commit/17a039051ffa20bf9dfb2169e9b9251756a9a697
- 2026-12-01 [engine jesdga95/basalt] Merge pull request #1086 from giveen/fix-1034 https://github.com/jesdga95/basalt/commit/6cb27b63d28571b42098f7724ee0a7ef0ade3672
- 2026-12-01 [engine jesdga95/basalt] Merge pull request #1035 from giveen/fix/converter-staging https://github.com/jesdga95/basalt/commit/d3e77ef22ce228e28ffac436f56b4e010eb4cd4c
- 2026-12-01 [engine jesdga95/basalt] Merge pull request #1033 from giveen/fix/slot-drain-generation https://github.com/jesdga95/basalt/commit/155f8931ded886899a66a5ca97ad47b673915563
- 2026-12-01 [engine jesdga95/basalt] Merge #945 (load plan charges the run's own use) onto main https://github.com/jesdga95/basalt/commit/9e56c66679e5bbdfd7091d5f0ae3f572866e82cd
- 2026-12-01 [engine jesdga95/basalt] Merge #311 (PLE n-gram table as IQ4_NL) onto main https://github.com/jesdga95/basalt/commit/f7a53a78759e7375096db70177f74e4cd758b201
- 2026-12-01 [engine jesdga95/basalt] Merge #1034 (score rows with mismatched targets) onto main https://github.com/jesdga95/basalt/commit/751d6f210e5c522463a8a220231a27321f9791ca
- 2026-12-01 [engine ikawrakow/ik_llama.cpp] ggml: skip preparation for masked MoE matmuls (#3043) https://github.com/ikawrakow/ik_llama.cpp/commit/fdf1a93a27af3e8a4518d6166b7651028658dd1e
- 2026-12-01 [engine ikawrakow/ik_llama.cpp] MoE cache: use the fused up/gate op on the CPU side of the share split (#3059) https://github.com/ikawrakow/ik_llama.cpp/commit/48a8cb47ed684846413ad3fcfc8c837cb03418a1
- 2026-12-01 [engine ikawrakow/ik_llama.cpp] CUDA: one warp per row for short IQK MMVQ rows (#3052) https://github.com/ikawrakow/ik_llama.cpp/commit/ee39ad96f0cacb1687c8f07403262dcdd765dba5

