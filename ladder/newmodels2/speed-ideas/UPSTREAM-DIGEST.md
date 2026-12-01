# Upstream digest (since 2026-11-30, generated 2026-12-01 08:02Z; 42 new, 62 total)

Triage rule (owner): for each NEW item that could help our B50 speed work (SYCL kernels, MTP/speculative, MoE/expert cache, KV, quant reorder, Level Zero/IGC/oneDNN, new engines' tricks), decide quickly: try it (build on N5, 49152-token screen, token parity), adopt if it helps, record the verdict in UPSTREAM-LOG.md.

## NEW
- 2026-12-01 [stack intel/llvm] nightly-2026-11-30 DPC++ daily 2026-11-30 https://github.com/intel/llvm/releases/tag/nightly-2026-11-30 | Daily build 2026-11-30
- 2026-12-01 [llama.cpp/src] qwen4exp : simplify the PLE conv graph (#33380) https://github.com/ggml-org/llama.cpp/commit/7dca4a8daa01d1c040332dddd2cd236eab494e86
- 2026-12-01 [llama.cpp/src] llama : budget graph nodes for KV cache rotation (#33382) https://github.com/ggml-org/llama.cpp/commit/713fee7fb05ceb2d5850dece2233019254da2055
- 2026-12-01 [llama.cpp/src] kv-cache : reuse SWA cells shared by several sequences once masked for all of them (#32309) https://github.com/ggml-org/llama.cpp/commit/ce94c097bc2e6d8023728ce9f85de8247264d8b7
- 2026-12-01 [llama.cpp/ggml/src/ggml-sycl] sycl: Add GDN Replay support (#32944) https://github.com/ggml-org/llama.cpp/commit/e89795bf78b5642f851d208c18e80de01eabbc3a
- 2026-12-01 [llama.cpp release] b12892 https://github.com/ggml-org/llama.cpp/releases/tag/b12892
- 2026-12-01 [llama.cpp release] b12887 https://github.com/ggml-org/llama.cpp/releases/tag/b12887
- 2026-12-01 [engine rizagp/inferzero] gemm_check: no resident W8 copy of the model, so discrete cards have room for the cases; the kit counts skips by reason (#117) https://github.com/rizagp/inferzero/commit/a69a2c5c30ee6af3cec6ee4e8fd27e3dc724dfec
- 2026-12-01 [engine rizagp/inferzero] The kit's step F always says how the server ended; the file says whether the kit finished (#117) https://github.com/rizagp/inferzero/commit/4450ce7785dcbcb695cf84d1c175ca2ef5bb369d
- 2026-12-01 [engine rizagp/inferzero] The kit's GPU kind from the device its runs use (PCI id); the launchers by ID first (#117) https://github.com/rizagp/inferzero/commit/29a017a3e9b62770f7c14110baeacd04f0acae56
- 2026-12-01 [engine rizagp/inferzero] The kit's "integrated" test reads the platform runz chose, not the platforms list (review) https://github.com/rizagp/inferzero/commit/bfcaa07c196f2d4386df7d5573209195031dba63
- 2026-12-01 [engine rizagp/inferzero] The kit and golden hash with .NET's SHA-256, not Get-FileHash (#117, GitHub issue #3) https://github.com/rizagp/inferzero/commit/0f8c6f5ff94a44b22c50fb726e9f2136a12854a8
- 2026-12-01 [engine rizagp/inferzero] Shared GEMM: three checkpoints where the layer must pay off (design 2a, plan item 4) https://github.com/rizagp/inferzero/commit/89f1a70c3be0364a1f3a48ce1f55fbd006786355
- 2026-12-01 [engine rizagp/inferzero] Merge the kit stack (fix/kit-root, fix/kit-kind, fix/kit-step-f; #117): the kit runs from any folder, the GPU kind from the card the runs use (PCI id), step F always says how the server ended and the file whether the kit finished; SHA-256 by .NET. Reviewed; checked in WSL and on Windows from another folder, with a Ctrl+C run; logits hashes equal golden's https://github.com/rizagp/inferzero/commit/4264aa9fe99fbd1a4bc0c99caf65881d6084e301
- 2026-12-01 [engine rizagp/inferzero] Merge main (guard-inhibit) into fix/kit-root; the review's fold-ins https://github.com/rizagp/inferzero/commit/dbb5177c7a729dda9e3f56866b01ce7807dd6db9
- 2026-12-01 [engine rizagp/inferzero] Merge fix/gemm-check-room: gemm_check takes no resident W8 copy of the model, so discrete cards have room for its cases; the kit counts skips by reason (#117; reviewed; the laptop's 4B table identical before and after, 1,397 lines; the discrete count is for contributors' next kit files) https://github.com/rizagp/inferzero/commit/a3158fe7c16e76c2d37d81c90a7600cad15e93fc
- 2026-12-01 [engine rizagp/inferzero] Merge branch 'fix/kit-step-f' into fix/gemm-check-room https://github.com/rizagp/inferzero/commit/b37d7630d3eaa09e762789dfbbcbce39031f3411
- 2026-12-01 [engine rizagp/inferzero] Merge branch 'fix/kit-step-f' into fix/gemm-check-room https://github.com/rizagp/inferzero/commit/70c4f4effdc7e005ed5b4b5dd5ee33238a74cb76
- 2026-12-01 [engine rizagp/inferzero] Merge branch 'fix/kit-root' into fix/kit-kind https://github.com/rizagp/inferzero/commit/80889c387e216d5fcce31679c81925680582d0cc
- 2026-12-01 [engine rizagp/inferzero] Merge branch 'fix/kit-root' into fix/kit-kind https://github.com/rizagp/inferzero/commit/640c41709c4a5e6dc0e45a0ad3f02465836e2997
- 2026-12-01 [engine rizagp/inferzero] Merge branch 'fix/kit-kind' into fix/kit-step-f https://github.com/rizagp/inferzero/commit/fcca2d36c877b7a6304984aff95df706db6495b7
- 2026-12-01 [engine rizagp/inferzero] Merge branch 'fix/kit-kind' into fix/kit-step-f https://github.com/rizagp/inferzero/commit/997a0458529499f646adf07dfcbdc4053a44d2b3
- 2026-12-01 [engine release rizagp/inferzero] 2026.12.01.01 2026.12.01.01 https://github.com/rizagp/inferzero/releases/tag/2026.12.01.01 | ## Linux recovers from a driver reset; Arc 140T prompts faster; the contributor kit proves the numbers  - **On Linux, a discrete card the driver recovered no longer asks for a restart** (#114). After a GPU hang or a lost device, the `xe` driver usually resets the card and it works again. The next st
- 2026-12-01 [engine jesdga95/basalt] community: refresh the Inkling-2-Mini row for main at e967a2a5c (#1085) https://github.com/jesdga95/basalt/commit/b42a5cc5981dc716f99c990faf5d5f3e7911f718
- 2026-12-01 [engine jesdga95/basalt] Merge pull request #1088 from giveen/fix-311 https://github.com/jesdga95/basalt/commit/c4556f219e94d424a76711e65e528cc457949f45
- 2026-12-01 [engine jesdga95/basalt] Merge pull request #1087 from giveen/fix-945 https://github.com/jesdga95/basalt/commit/17a039051ffa20bf9dfb2169e9b9251756a9a697
- 2026-12-01 [engine jesdga95/basalt] Merge pull request #1086 from giveen/fix-1034 https://github.com/jesdga95/basalt/commit/6cb27b63d28571b42098f7724ee0a7ef0ade3672
- 2026-12-01 [engine jesdga95/basalt] Merge pull request #1084 from giveen/ink-1021 https://github.com/jesdga95/basalt/commit/e967a2a5ce36364e30b1c5c2582bab69c15c0840
- 2026-12-01 [engine jesdga95/basalt] Merge pull request #1083 from giveen/ink-928 https://github.com/jesdga95/basalt/commit/2d11815abfb444ebeed3866e52ac6b9aebfeff8c
- 2026-12-01 [engine jesdga95/basalt] Merge pull request #1081 from giveen/ink-930 https://github.com/jesdga95/basalt/commit/6990737c4c0a2397b0f64ea6b227e50ee12b5bbe
- 2026-12-01 [engine jesdga95/basalt] Merge pull request #1035 from giveen/fix/converter-staging https://github.com/jesdga95/basalt/commit/d3e77ef22ce228e28ffac436f56b4e010eb4cd4c
- 2026-12-01 [engine jesdga95/basalt] Merge pull request #1033 from giveen/fix/slot-drain-generation https://github.com/jesdga95/basalt/commit/155f8931ded886899a66a5ca97ad47b673915563
- 2026-12-01 [engine jesdga95/basalt] Merge pull request #1032 from giveen/fix/batch-silence-watchdog https://github.com/jesdga95/basalt/commit/7814cd2c153a1036c156c4a07d89a5b7017dc29f
- 2026-12-01 [engine jesdga95/basalt] Merge branch 'pr-928' into ink-928 https://github.com/jesdga95/basalt/commit/5d4971e2420b52bf949f340dad894df9ca89be9e
- 2026-12-01 [engine jesdga95/basalt] Merge #945 (load plan charges the run's own use) onto main https://github.com/jesdga95/basalt/commit/9e56c66679e5bbdfd7091d5f0ae3f572866e82cd
- 2026-12-01 [engine jesdga95/basalt] Merge #311 (PLE n-gram table as IQ4_NL) onto main https://github.com/jesdga95/basalt/commit/f7a53a78759e7375096db70177f74e4cd758b201
- 2026-12-01 [engine jesdga95/basalt] Merge #1034 (score rows with mismatched targets) onto main https://github.com/jesdga95/basalt/commit/751d6f210e5c522463a8a220231a27321f9791ca
- 2026-12-01 [engine jesdga95/basalt] Merge #1021 (Inkling prefill yields to short requests) onto #928 https://github.com/jesdga95/basalt/commit/03aa14bd3254bfb5d0c61435bb6587eb350a6692
- 2026-12-01 [engine ikawrakow/ik_llama.cpp] ggml: skip preparation for masked MoE matmuls (#3043) https://github.com/ikawrakow/ik_llama.cpp/commit/fdf1a93a27af3e8a4518d6166b7651028658dd1e
- 2026-12-01 [engine ikawrakow/ik_llama.cpp] MoE cache: use the fused up/gate op on the CPU side of the share split (#3059) https://github.com/ikawrakow/ik_llama.cpp/commit/48a8cb47ed684846413ad3fcfc8c837cb03418a1
- 2026-12-01 [engine ikawrakow/ik_llama.cpp] CUDA: one warp per row for short IQK MMVQ rows (#3052) https://github.com/ikawrakow/ik_llama.cpp/commit/ee39ad96f0cacb1687c8f07403262dcdd765dba5
- 2026-11-30 [llama.cpp release] b12870 https://github.com/ggml-org/llama.cpp/releases/tag/b12870

## ALREADY SEEN
- 2026-11-30 [llama.cpp/src] model: add get_yarn_attn_factor (#33314) https://github.com/ggml-org/llama.cpp/commit/a346a49f8880f3a29f9ba18b0fe9a55ecce58976
- 2026-11-30 [llama.cpp/src] llama: Fix the Clef-Flash model loading crash on arm cpus (#32962) https://github.com/ggml-org/llama.cpp/commit/49f972e13961cddbe7d0545945267574a4bc1a04
- 2026-11-30 [llama.cpp/src] ggml : clean up FA bias API (#33178) https://github.com/ggml-org/llama.cpp/commit/aa631e031e8043809cc9e79ad0a1488dcd80c4db
- 2026-11-30 [llama.cpp/ggml/src/ggml-sycl] sycl: convert f32 to f8_e4m3 without frexpf in device code (#33035) https://github.com/ggml-org/llama.cpp/commit/bf062c60187c94a50aa292ed79fda3e1f0e03ab1
- 2026-11-30 [llama.cpp/ggml/src/ggml-sycl] sycl : fix batched f16 mul_mat with broadcast batches and strided src1 (#33214) https://github.com/ggml-org/llama.cpp/commit/9bb00f98c4846f1a2841a61b2096c215889129fa
- 2026-11-30 [llama.cpp/ggml/src/ggml-sycl] ggml : clean up FA bias API (#33178) https://github.com/ggml-org/llama.cpp/commit/aa631e031e8043809cc9e79ad0a1488dcd80c4db
- 2026-11-30 [llama.cpp/common] common : share the kv arg parser with llama-bench (#32831) https://github.com/ggml-org/llama.cpp/commit/9fcc40d3d4c42d8187e567243f840899985929e0
- 2026-11-30 [llama.cpp/common] common : fix Qwen3-ASR transcription context placement (#33075) (#33135) https://github.com/ggml-org/llama.cpp/commit/2924a0e26b10f75e3f970443d5fca204cea4cae1
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] server: tolerate whitespace-only checkpoint divergence (#3038) https://github.com/ikawrakow/ik_llama.cpp/commit/cf1d7333b442c35c2c471e0fcd0fac7d9cabedc5
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] reuse target window feature for dflash/dspark (#3046) https://github.com/ikawrakow/ik_llama.cpp/commit/04cadf1200cbac4ad6a3b19f3984ac83ea05d057
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] moe-cache: fix lookup for small batches (#3030) https://github.com/ikawrakow/ik_llama.cpp/commit/81c6162927ee18b1ae51044270ce5a2c94d1c90b
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] moe-cache: add situ support for cpu misses (#3037) https://github.com/ikawrakow/ik_llama.cpp/commit/bd88eafe4ecb6bcafaad29d6e6c2b5f2e98c751a
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] iqk: fix GCC 16 aarch64 build warnings (#3032) https://github.com/ikawrakow/ik_llama.cpp/commit/ec3e2ad689fa30080891f2f546d20cef0240790e
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] iqk: NEON kernels for MXFP4_R8 and Q2_0_R8 (#3049) https://github.com/ikawrakow/ik_llama.cpp/commit/bbdab7fe909dab2b4a508e228a11e649daf058ea
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] fix(gemma4): non-causal vision with compacted SWA cache (#3034) https://github.com/ikawrakow/ik_llama.cpp/commit/87d6c791c1628c43be52121c75db2685a7d4babe
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] common : translate unanchored JSON schema patterns to search rules (#3035) https://github.com/ikawrakow/ik_llama.cpp/commit/a0f285fb92b62591ec0f7d00c4db0e0153478cae
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] Q3_K_R4 Cuda kernel for -RTR (#3023) https://github.com/ikawrakow/ik_llama.cpp/commit/2491afed0e6619ee23bdf6f55816512ab87d82a7
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] MXFP4_R8 CUDA kernel for -RTR repacking. (#3027) https://github.com/ikawrakow/ik_llama.cpp/commit/d79124f516dc570791f5be315f3c45ef7919a68d
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] CUDA concatenations (#3048) https://github.com/ikawrakow/ik_llama.cpp/commit/313297c51492c9357b5cbadab1f9e8522632a290
- 2026-11-30 [engine ikawrakow/ik_llama.cpp] CUDA FA: stage q8_0/q4_0 KV tiles in 2-8 row MMA batches (#3051) https://github.com/ikawrakow/ik_llama.cpp/commit/63e7c70ee79c2c2e2e08715a5db5f8e519c4a258

