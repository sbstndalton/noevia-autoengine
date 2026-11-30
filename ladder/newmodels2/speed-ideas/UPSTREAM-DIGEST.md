# Upstream digest (since 2026-11-29, generated 2026-11-30 08:01Z; 37 new, 40 total)

Triage rule (owner): for each NEW item that could help our B50 speed work (SYCL kernels, MTP/speculative, MoE/expert cache, KV, quant reorder, Level Zero/IGC/oneDNN, new engines' tricks), decide quickly: try it (build on N5, 49152-token screen, token parity), adopt if it helps, record the verdict in UPSTREAM-LOG.md.

## NEW
- 2026-11-30 [llama.cpp/src] ggml : clean up FA bias API (#33178) https://github.com/ggml-org/llama.cpp/commit/aa631e031e8043809cc9e79ad0a1488dcd80c4db
- 2026-11-30 [llama.cpp/ggml/src/ggml-sycl] sycl: convert f32 to f8_e4m3 without frexpf in device code (#33035) https://github.com/ggml-org/llama.cpp/commit/bf062c60187c94a50aa292ed79fda3e1f0e03ab1
- 2026-11-30 [llama.cpp/ggml/src/ggml-sycl] ggml : clean up FA bias API (#33178) https://github.com/ggml-org/llama.cpp/commit/aa631e031e8043809cc9e79ad0a1488dcd80c4db
- 2026-11-30 [llama.cpp/common] common : share the kv arg parser with llama-bench (#32831) https://github.com/ggml-org/llama.cpp/commit/9fcc40d3d4c42d8187e567243f840899985929e0
- 2026-11-30 [llama.cpp release] b12857 https://github.com/ggml-org/llama.cpp/releases/tag/b12857
- 2026-11-30 [llama.cpp release] b12856 https://github.com/ggml-org/llama.cpp/releases/tag/b12856
- 2026-11-30 [llama.cpp release] b12855 https://github.com/ggml-org/llama.cpp/releases/tag/b12855
- 2026-11-30 [engine jesdga95/basalt] qwen35moe: the MTP drafter's kernels as programmatic dependents https://github.com/jesdga95/basalt/commit/58571ded66adf26b9454e29e89d5e621c0a764a0
- 2026-11-30 [engine jesdga95/basalt] qwen35moe: the MTP drafter's head rows as an NVFP4 copy https://github.com/jesdga95/basalt/commit/f96e189d2a2f245d659d009c16f14454a153658c
- 2026-11-30 [engine jesdga95/basalt] qwen35moe: run the routed-expert chain as programmatic dependents https://github.com/jesdga95/basalt/commit/8770d4902d0c9da940f708f505fae341612bfc78
- 2026-11-30 [engine jesdga95/basalt] glm5next: the parity oracles use std::exp, not std::expf https://github.com/jesdga95/basalt/commit/4c3db4bf0ee91bf911082c6769660b6c2db6e3e5
- 2026-11-30 [engine jesdga95/basalt] glm5next: put_words copies with std::memcpy https://github.com/jesdga95/basalt/commit/b5431e76f2b3a529069c08b2ea28244f4d7aa515
- 2026-11-30 [engine jesdga95/basalt] community: Qwen3.6-35B-A3B NVFP4 run on 58571ded (RTX 5090) https://github.com/jesdga95/basalt/commit/1353beb21aa6c421240a790275c27eeddf95b85a
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #967 from larryllr/fix/grammar-hy4-inkling2-tool-forms https://github.com/jesdga95/basalt/commit/4eb74157a37b28482dcd275532aa111f6f99692d
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #966 from larryllr/fix/grammar-json-schema-bounds https://github.com/jesdga95/basalt/commit/b708bc6cf5a534ffa73ed5f3d2f326c703597407
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #965 from larryllr/fix/grammar-utf8-walk-and-oob-guard https://github.com/jesdga95/basalt/commit/f2622d8e69413270edd78a7662a6250961010d09
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #961 from larryllr/fix/serve-anthropic-tool-order-and-responses-cancel https://github.com/jesdga95/basalt/commit/ec5a0a6088a9d981b0cb472918925976cb7ad186
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #960 from larryllr/fix/serve-output-parser-and-validation https://github.com/jesdga95/basalt/commit/f1db44c8a9c87006eaed51d71a6e124b168e512c
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #817 from yomgui1/glm-5.3-flash-support https://github.com/jesdga95/basalt/commit/dc1b6cf34d74e0fd0074bbf96ea676e3042f5e20
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #443 from woodsonl/serve-thinking-wrap-up https://github.com/jesdga95/basalt/commit/e0c302d498be12a9507a02d314518ac4c48ad842
- 2026-11-30 [engine jesdga95/basalt] Merge pull request #1013 from giveen/salvage/826-stochastic-dspark https://github.com/jesdga95/basalt/commit/a4b8e06e14d29eb6be34b930c4a55cf7825d4ae6
- 2026-11-30 [engine jesdga95/basalt] Merge main into the glm5next branch https://github.com/jesdga95/basalt/commit/b1d95e4882216e4ae20c29c489d25cc4eed26d0c
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] server: tolerate whitespace-only checkpoint divergence (#3038) https://github.com/ikawrakow/ik_llama.cpp/commit/cf1d7333b442c35c2c471e0fcd0fac7d9cabedc5
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] sampling : read the sampling parameters after llama_sampling_prepare() (#3021) https://github.com/ikawrakow/ik_llama.cpp/commit/c67ef3a249659ba1e64c25407a784f95b5251b30
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] reuse target window feature for dflash/dspark (#3046) https://github.com/ikawrakow/ik_llama.cpp/commit/04cadf1200cbac4ad6a3b19f3984ac83ea05d057
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] moe-cache: fix lookup for small batches (#3030) https://github.com/ikawrakow/ik_llama.cpp/commit/81c6162927ee18b1ae51044270ce5a2c94d1c90b
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] moe-cache: add situ support for cpu misses (#3037) https://github.com/ikawrakow/ik_llama.cpp/commit/bd88eafe4ecb6bcafaad29d6e6c2b5f2e98c751a
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] iqk: fix GCC 16 aarch64 build warnings (#3032) https://github.com/ikawrakow/ik_llama.cpp/commit/ec3e2ad689fa30080891f2f546d20cef0240790e
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] iqk: NEON kernels for MXFP4_R8 and Q2_0_R8 (#3049) https://github.com/ikawrakow/ik_llama.cpp/commit/bbdab7fe909dab2b4a508e228a11e649daf058ea
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] inkling2: compute the relative bias inside FA (#3019) https://github.com/ikawrakow/ik_llama.cpp/commit/da9549d78b9522768cb0e34c8c47a915f1f9da44
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] fix(gemma4): non-causal vision with compacted SWA cache (#3034) https://github.com/ikawrakow/ik_llama.cpp/commit/87d6c791c1628c43be52121c75db2685a7d4babe
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] common : translate unanchored JSON schema patterns to search rules (#3035) https://github.com/ikawrakow/ik_llama.cpp/commit/a0f285fb92b62591ec0f7d00c4db0e0153478cae
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] Q3_K_R4 Cuda kernel for -RTR (#3023) https://github.com/ikawrakow/ik_llama.cpp/commit/2491afed0e6619ee23bdf6f55816512ab87d82a7
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] MXFP4_R8 CUDA kernel for -RTR repacking. (#3027) https://github.com/ikawrakow/ik_llama.cpp/commit/d79124f516dc570791f5be315f3c45ef7919a68d
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] Inkling2 mix op (#3024) https://github.com/ikawrakow/ik_llama.cpp/commit/9c2b90b78b939cb8e871da3e3fc88c44b8514020
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] Faster AVX2 top-1 (#3022) https://github.com/ikawrakow/ik_llama.cpp/commit/bdca259b93559a3c77eb977fd39a518071c65447
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] CUDA concatenations (#3048) https://github.com/ikawrakow/ik_llama.cpp/commit/313297c51492c9357b5cbadab1f9e8522632a290

## ALREADY SEEN
- 2026-11-29 [stack intel/llvm] nightly-2026-11-29 DPC++ daily 2026-11-29 https://github.com/intel/llvm/releases/tag/nightly-2026-11-29 | Daily build 2026-11-29
- 2026-11-29 [llama.cpp/src] models : add MiniCPM5 MoE support (#32644) https://github.com/ggml-org/llama.cpp/commit/e18d1b21505423004e48b85403e3c699407e97c1
- 2026-11-29 [llama.cpp/src] gemma4 : fix 12B model size label (#33275) https://github.com/ggml-org/llama.cpp/commit/db1165480c214ae0634bb6ad8a6ddc3783f6022b

