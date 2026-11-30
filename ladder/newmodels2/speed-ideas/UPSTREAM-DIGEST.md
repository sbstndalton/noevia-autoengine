# Upstream digest (since 2026-11-30, generated 2026-11-30 20:01Z; 38 new, 56 total)

Triage rule (owner): for each NEW item that could help our B50 speed work (SYCL kernels, MTP/speculative, MoE/expert cache, KV, quant reorder, Level Zero/IGC/oneDNN, new engines' tricks), decide quickly: try it (build on N5, 49152-token screen, token parity), adopt if it helps, record the verdict in UPSTREAM-LOG.md.

## NEW
- 2026-11-30 [llama.cpp/src] model: add get_yarn_attn_factor (#33314) https://github.com/ggml-org/llama.cpp/commit/a346a49f8880f3a29f9ba18b0fe9a55ecce58976
- 2026-11-30 [llama.cpp/src] llama: Fix the Clef-Flash model loading crash on arm cpus (#32962) https://github.com/ggml-org/llama.cpp/commit/49f972e13961cddbe7d0545945267574a4bc1a04
- 2026-11-30 [llama.cpp/ggml/src/ggml-sycl] sycl : fix batched f16 mul_mat with broadcast batches and strided src1 (#33214) https://github.com/ggml-org/llama.cpp/commit/9bb00f98c4846f1a2841a61b2096c215889129fa
- 2026-11-30 [llama.cpp/common] common : fix Qwen3-ASR transcription context placement (#33075) (#33135) https://github.com/ggml-org/llama.cpp/commit/2924a0e26b10f75e3f970443d5fca204cea4cae1
- 2026-11-30 [llama.cpp release] b12868 https://github.com/ggml-org/llama.cpp/releases/tag/b12868
- 2026-11-30 [llama.cpp release] b12867 https://github.com/ggml-org/llama.cpp/releases/tag/b12867
- 2026-11-30 [llama.cpp release] b12864 https://github.com/ggml-org/llama.cpp/releases/tag/b12864
- 2026-11-30 [engine rizagp/inferzero] tests/test_launch_budget.ps1: launches a token and a 512 chunk must not grow (Phase 1's rule) https://github.com/rizagp/inferzero/commit/6bcbc53d77d36ff8fb4d34f5fc5ba924dccbd829
- 2026-11-30 [engine rizagp/inferzero] test_launch_budget.ps1: NOTHING CHECKED fails (every model skipped); -AllowNone for a card without rows https://github.com/rizagp/inferzero/commit/87dea7c38f4de26feb2ea8fb933d572414bb57ef
- 2026-11-30 [engine rizagp/inferzero] runz --prof's TOPS note: a 256-byte buffer (the review: 128 cut the XMX figure off on XMX cards) https://github.com/rizagp/inferzero/commit/347b4541d91a1fe6798fc83f6548ad83206b9e92
- 2026-11-30 [engine rizagp/inferzero] hang-probe: the watchdog covers the runtime's start on the card that hung (the review) https://github.com/rizagp/inferzero/commit/83e2f2ad9c317160500a0f7821d6d1464ee91a8c
- 2026-11-30 [engine rizagp/inferzero] gemm_golden.ps1 depth: prompts end where the text ends; --list-models read in two steps (5.1) https://github.com/rizagp/inferzero/commit/9ab672a913b8ef60e410f8e7c013bbca86a7cbcf
- 2026-11-30 [engine rizagp/inferzero] The depth item's tools: gemm_golden.ps1's depth kind, the kit's -Depth; F's no-cap rows on this build https://github.com/rizagp/inferzero/commit/9c92cb7868fb0baeb695276fdb45573c5870d882
- 2026-11-30 [engine rizagp/inferzero] The Phase 0 audit's fixes (2026-11-30 #1-#9 and nits): peaks per GPU, the DP4a / XMX share, the card's PCI id, golden SKIP rows https://github.com/rizagp/inferzero/commit/82247965ae22cc7a7f393d19be67e3c9b5deec6d
- 2026-11-30 [engine rizagp/inferzero] The Arc 140T preset: ARC_140T_BIG on by default (the user: "make ARC_140T_BIG the default"); =0 turns it off https://github.com/rizagp/inferzero/commit/1c1d44fa4b838121461a4360fdb825da3592d2dd
- 2026-11-30 [engine rizagp/inferzero] Table G's runs on the laptop and tests/launch_budget.txt https://github.com/rizagp/inferzero/commit/3e695e7d48af7950cade2bd346cc55f4201b1748
- 2026-11-30 [engine rizagp/inferzero] Plan: Inkling's depth finding from Phase 0's E at depth (prompt 66 -> 17 tok/s and generation 8.6 -> 2.4 from 512 to 32K on the 125H, worse than linear; the 35B keeps 80 % at 64K) added to item 7's done criteria; a missing line break fixed https://github.com/rizagp/inferzero/commit/fb19601651fa66977a4b14b73c4fa49fcbdd1987
- 2026-11-30 [engine rizagp/inferzero] Plan item 8: the laptop's own register spills from Phase 0's E runs (moe_gateup_q / moe_down_q TM 8-16 up to 1,600 B, moe_rg 768 B; gdn_conv 1,024-1,600 B and attn_prep 224 B on every Qwen model, fitted in place with the 27B pilot) https://github.com/rizagp/inferzero/commit/0309e8f698ba7c58e62b5f7f26c6b4e6ffbcc47a
- 2026-11-30 [engine rizagp/inferzero] Merge fix/phase0-tables-r: Phase 0's tables and the audit's fixes (reviewed; golden 100 runs 0 not ok, launch budget 0 over in 5.1 and 7) https://github.com/rizagp/inferzero/commit/2e6063f31bb04fd124e169b1abcea95fd421d190
- 2026-11-30 [engine rizagp/inferzero] Merge fix/hang-probe: #114, a Linux discrete card probes itself after a hang and clears the marker; a richer marker (reviewed) https://github.com/rizagp/inferzero/commit/6fff484a7cde95f470ecd4b3bd40a7781cdb69a4
- 2026-11-30 [engine rizagp/inferzero] Merge fix/140t-big-default: ARC_140T_BIG on by default on the 140T preset (reviewed; three owners' runs, the laptop's golden unchanged) https://github.com/rizagp/inferzero/commit/540f917754ad88a7ebfa2539667165e56611167c
- 2026-11-30 [engine rizagp/inferzero] #114: after a hang or a lost device, a Linux discrete card probes itself and clears the marker; a richer marker https://github.com/rizagp/inferzero/commit/9eb1208c782e684830bf35c4ca3a950c2000a65e
- 2026-11-30 [engine jesdga95/basalt] community: DaHoodie two RTX PRO 4500 peer row for Qwen3.8-Flash-Next NVFP4 (#1054) https://github.com/jesdga95/basalt/commit/69e68dab86874ef675d8afc642d27005427c3678
- 2026-11-30 [engine jesdga95/basalt] community: DaHoodie two RTX PRO 4500 peer row for DeepSeek-V4.1-Flash NVFP4 https://github.com/jesdga95/basalt/commit/b03828c289efea1fca60b22451d68aca5916eb7f
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #988 from WeiLiuu/serve/raw-completion-logit-bias https://github.com/jesdga95/basalt/commit/3535d7777525021d3be464ae3291c482ead95679
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #987 from WeiLiuu/quality/recorded-target-logprob https://github.com/jesdga95/basalt/commit/6cb1e83c71fb7b92e21e916afe7a7533dc403950
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #969 from larryllr/fix/cli-model-help-flag-crash https://github.com/jesdga95/basalt/commit/2456adf44a042ff04f953435f05aae1f8ebdcaf4
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #968 from larryllr/perf/grammar-lossless-mask-caching https://github.com/jesdga95/basalt/commit/8971de3b0a4cc2f228ed5c85c2fae88fae6d0803
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #963 from larryllr/fix/serve-webui-3slot-ccd-and-logs https://github.com/jesdga95/basalt/commit/d47b3fdf919571fbd97e4f7c17771916ed18f509
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #962 from larryllr/fix/serve-telemetry-nvml-v2 https://github.com/jesdga95/basalt/commit/0f0b5ea219155b2f556ad03bb6ef4cadd37ea5ec
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #897 from larryllr/fix/qwen4exp-multigpu-ondevice-gdn-split-peer https://github.com/jesdga95/basalt/commit/00749c50b4318072f5536eb38b907f1fb130a307
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #882 from larryllr/fix/core-cuda-vmm-weights-transfer-safety https://github.com/jesdga95/basalt/commit/6fac4171481383ac47b4332e5d5de954ef1ec6a5
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #767 from jemo19/fix/peer-slot-reuse https://github.com/jesdga95/basalt/commit/c6e10732659d0d8f13f64de55d059109c66931b1
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #1053 from DaRealDaHoodie/community/dahoodie-dsv-nvfp4-2x4500 https://github.com/jesdga95/basalt/commit/0ac85237dc1ecc5c493f91b8ffe5a4200e202bb1
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #1052 from DaRealDaHoodie/community/dahoodie-dsv-iq2-2x4500 https://github.com/jesdga95/basalt/commit/612bd2d40c6a1be75caccf4245204859e55f8962
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #1049 from giveen/kv-k8v5-experiment https://github.com/jesdga95/basalt/commit/7758b1ffd4797150718abd6e003c509d82c45489
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #1029 from tselle/community/tselle-5090-v0.6.0 https://github.com/jesdga95/basalt/commit/e6d15658aa2e538cfee5bbb92b55f44701ab0897
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] CUDA FA: stage q8_0/q4_0 KV tiles in 2-8 row MMA batches (#3051) https://github.com/ikawrakow/ik_llama.cpp/commit/63e7c70ee79c2c2e2e08715a5db5f8e519c4a258

## ALREADY SEEN
- 2026-11-30 [llama.cpp/src] ggml : clean up FA bias API (#33178) https://github.com/ggml-org/llama.cpp/commit/aa631e031e8043809cc9e79ad0a1488dcd80c4db
- 2026-11-30 [llama.cpp/ggml/src/ggml-sycl] sycl: convert f32 to f8_e4m3 without frexpf in device code (#33035) https://github.com/ggml-org/llama.cpp/commit/bf062c60187c94a50aa292ed79fda3e1f0e03ab1
- 2026-11-30 [llama.cpp/ggml/src/ggml-sycl] ggml : clean up FA bias API (#33178) https://github.com/ggml-org/llama.cpp/commit/aa631e031e8043809cc9e79ad0a1488dcd80c4db
- 2026-11-30 [llama.cpp/common] common : share the kv arg parser with llama-bench (#32831) https://github.com/ggml-org/llama.cpp/commit/9fcc40d3d4c42d8187e567243f840899985929e0
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] server: tolerate whitespace-only checkpoint divergence (#3038) https://github.com/ikawrakow/ik_llama.cpp/commit/cf1d7333b442c35c2c471e0fcd0fac7d9cabedc5
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] sampling : read the sampling parameters after llama_sampling_prepare() (#3021) https://github.com/ikawrakow/ik_llama.cpp/commit/c67ef3a249659ba1e64c25407a784f95b5251b30
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] reuse target window feature for dflash/dspark (#3046) https://github.com/ikawrakow/ik_llama.cpp/commit/04cadf1200cbac4ad6a3b19f3984ac83ea05d057
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] moe-cache: fix lookup for small batches (#3030) https://github.com/ikawrakow/ik_llama.cpp/commit/81c6162927ee18b1ae51044270ce5a2c94d1c90b
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] moe-cache: add situ support for cpu misses (#3037) https://github.com/ikawrakow/ik_llama.cpp/commit/bd88eafe4ecb6bcafaad29d6e6c2b5f2e98c751a
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] iqk: fix GCC 16 aarch64 build warnings (#3032) https://github.com/ikawrakow/ik_llama.cpp/commit/ec3e2ad689fa30080891f2f546d20cef0240790e
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] iqk: NEON kernels for MXFP4_R8 and Q2_0_R8 (#3049) https://github.com/ikawrakow/ik_llama.cpp/commit/bbdab7fe909dab2b4a508e228a11e649daf058ea
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] fix(gemma4): non-causal vision with compacted SWA cache (#3034) https://github.com/ikawrakow/ik_llama.cpp/commit/87d6c791c1628c43be52121c75db2685a7d4babe
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] common : translate unanchored JSON schema patterns to search rules (#3035) https://github.com/ikawrakow/ik_llama.cpp/commit/a0f285fb92b62591ec0f7d00c4db0e0153478cae
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] Q3_K_R4 Cuda kernel for -RTR (#3023) https://github.com/ikawrakow/ik_llama.cpp/commit/2491afed0e6619ee23bdf6f55816512ab87d82a7
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] MXFP4_R8 CUDA kernel for -RTR repacking. (#3027) https://github.com/ikawrakow/ik_llama.cpp/commit/d79124f516dc570791f5be315f3c45ef7919a68d
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] Inkling2 mix op (#3024) https://github.com/ikawrakow/ik_llama.cpp/commit/9c2b90b78b939cb8e871da3e3fc88c44b8514020
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] Faster AVX2 top-1 (#3022) https://github.com/ikawrakow/ik_llama.cpp/commit/bdca259b93559a3c77eb977fd39a518071c65447
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] CUDA concatenations (#3048) https://github.com/ikawrakow/ik_llama.cpp/commit/313297c51492c9357b5cbadab1f9e8522632a290

