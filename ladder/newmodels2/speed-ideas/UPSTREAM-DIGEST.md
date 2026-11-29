# Upstream digest (since 2026-11-28, generated 2026-11-29 08:01Z; 15 new, 42 total)

Triage rule (owner): for each NEW item that could help our B50 speed work (SYCL kernels, MTP/speculative, MoE/expert cache, KV, quant reorder, Level Zero/IGC/oneDNN, new engines' tricks), decide quickly: try it (build on N5, 49152-token screen, token parity), adopt if it helps, record the verdict in UPSTREAM-LOG.md.

## NEW
- 2026-11-29 [stack intel/llvm] nightly-2026-11-29 DPC++ daily 2026-11-29 https://github.com/intel/llvm/releases/tag/nightly-2026-11-29 | Daily build 2026-11-29
- 2026-11-29 [engine jesdga95/basalt] community: add Hunting4you UD-IQ2_XS + BF16 engram Flash-Next run (RTX 5070 Ti Laptop) (#957) https://github.com/jesdga95/basalt/commit/8ae27925280017975188073d99f486591e1adc19
- 2026-11-29 [engine jesdga95/basalt] ci: /ask answers a question about a pull request in review.yml (#950) https://github.com/jesdga95/basalt/commit/065457b1cca96138518c941a0007b33466c90a1f
- 2026-11-29 [engine jesdga95/basalt] Merge pull request #942 from Icehunter/qwen35moe-fp4-prefill https://github.com/jesdga95/basalt/commit/f9b29ea36f485154a81730fe223eb18a5791acce
- 2026-11-29 [engine jesdga95/basalt] Merge main into qwen35moe-fp4-prefill https://github.com/jesdga95/basalt/commit/a5e2b18b06ffd21f5a145fbf13a67a459c1ad440
- 2026-11-28 [llama.cpp/src] unicode : speed up tokenization (#33164) https://github.com/ggml-org/llama.cpp/commit/a43d06ef90598b075210208f4f21a2a6f00e05d4
- 2026-11-28 [llama.cpp release] b12843 https://github.com/ggml-org/llama.cpp/releases/tag/b12843
- 2026-11-28 [llama.cpp release] b12842 https://github.com/ggml-org/llama.cpp/releases/tag/b12842
- 2026-11-28 [llama.cpp release] b12840 https://github.com/ggml-org/llama.cpp/releases/tag/b12840
- 2026-11-28 [engine jesdga95/basalt] prefill: the FP4 experts header names both softcaps https://github.com/jesdga95/basalt/commit/62d2372ee658b021a53670babb664868afef8c18
- 2026-11-28 [engine jesdga95/basalt] docs: add Qwen3.8-35B-A3B model, precision, pack, build, and community entries https://github.com/jesdga95/basalt/commit/3827280766adb4bb0fd036f40622f856469da19b
- 2026-11-28 [engine jesdga95/basalt] Merge upstream main into main https://github.com/jesdga95/basalt/commit/c3d9fdb9ed6a8201f850ab6b9db6a792df671385
- 2026-11-28 [engine jesdga95/basalt] Merge pull request #820 from Icehunter/main https://github.com/jesdga95/basalt/commit/148bc44915cfe428215859137dbb68994fa34006
- 2026-11-28 [engine jesdga95/basalt] Merge main into qwen35moe-fp4-prefill https://github.com/jesdga95/basalt/commit/0c750ff840629e681243a1a56c64bc930264b922
- 2026-11-28 [engine jesdga95/basalt] Merge main into qwen35moe PR and resolve docs/models/index.md https://github.com/jesdga95/basalt/commit/a5287241af6d164bdc5494e8d9f1b238a72d19c5

## ALREADY SEEN
- 2026-11-28 [stack intel/llvm] nightly-2026-11-28 DPC++ daily 2026-11-28 https://github.com/intel/llvm/releases/tag/nightly-2026-11-28 | Daily build 2026-11-28
- 2026-11-28 [engine rizagp/inferzero] gemm_check: the 35B's device lost found (a null stage buffer); decode_w8 refuses one; --stage https://github.com/rizagp/inferzero/commit/7f8799962d2730a42f1f5337b58ef7bbf9ca44ca
- 2026-11-28 [engine rizagp/inferzero] gemm_check stage 3 passes: the 35B-A3B's experts, 3 layers x 3 routings; expert paths counted apart in the summary; CHANGELOG https://github.com/rizagp/inferzero/commit/414f5f89bdbea12a84f6dd61232498c093ec4f5e
- 2026-11-28 [engine rizagp/inferzero] fix/xram-budget: the tier's room and guard as pure functions with a host-only test; no tier on the iGPU (the Researcher) https://github.com/rizagp/inferzero/commit/b247bb9afbc2111c9bdb62d7ccd9e45ad9bf71cb
- 2026-11-28 [engine rizagp/inferzero] fix/xram-budget: the guard's locked step in xram_plan.h (guarded_alloc), tested with threads at the edge; the sums' chunk case https://github.com/rizagp/inferzero/commit/ea55c37ebfca105d0ce97ea1ecb7538edcd8b2b2
- 2026-11-28 [engine rizagp/inferzero] fix/xram-budget: the guard's check and allocation one step for the process (a mutex); the sums counted at the largest chunk (the Researcher's review of c85d0d9) https://github.com/rizagp/inferzero/commit/e25676bed71c6b1f83d90cd9809166efbb1d1d27
- 2026-11-28 [engine rizagp/inferzero] fix/xram-budget: the RAM tier's runtime guard, the split's size from its known mapped buffers, unknown ARC_* marked (PR #100) https://github.com/rizagp/inferzero/commit/c85d0d9499c08c2789a3e122c37e1674d30086b6
- 2026-11-28 [engine rizagp/inferzero] docs/plan-2026-11-30.md: the queue in order (the user): fix/xram-budget now beside Phase 0 (a default fails on manoreken2's 4 x B60), Phase 0's rest, the after-Phase-0 fixes beside Phase 1, Phases 1-3; releases built on the laptop https://github.com/rizagp/inferzero/commit/b1370cc84dd7e10fcab6a50b229ef1621f636c5d
- 2026-11-28 [engine rizagp/inferzero] docs/gemm-inventory.md K: gemm_check's proofs (the stacks and moe_rg bit for bit), the fusion rows' form column, its findings (add_norm_quant, moe_down_q GROWS, the NVFP4 gemv spill); a literal backtick-n fixed https://github.com/rizagp/inferzero/commit/9017fab33136f69a86440bbbe9d08f7f4b8b5052
- 2026-11-28 [engine rizagp/inferzero] decode_w8's guard: the header buffer's size too (8 words a group for the per-32 types, 10 for the rest and the mins form; the Researcher's review of 7f87999) https://github.com/rizagp/inferzero/commit/fa995d6c10d53b65154eccbc49f863fc4d0e7d3f
- 2026-11-28 [engine rizagp/inferzero] Merge fix/xram-budget: the guard's locked step as xram::guarded_alloc, tested with threads at the edge (PR #100) https://github.com/rizagp/inferzero/commit/ebd3bb5fbe5229814b7816304ed61419de1ef67f
- 2026-11-28 [engine rizagp/inferzero] Merge fix/xram-budget: the RAM tier's room from every GPU's mapped buffers and a runtime guard under Windows' mapping budget; unknown ARC_* switches named (PR #100) https://github.com/rizagp/inferzero/commit/7cf2f46be789fe5aa3cdd6ef0886a1d33b8638d8
- 2026-11-28 [engine rizagp/inferzero] Merge feat/gemm-check: tools/gemm_check, today's GEMM, fused and expert forms against CPU references at random sizes (Phase 0, design step 0); decode_w8 refuses a missing or small buffer https://github.com/rizagp/inferzero/commit/e055af21f5090c8b12993a8e46df9e039b1e454d
- 2026-11-28 [engine rizagp/inferzero] .github/release-notes/2026.11.28.01.md: the RAM tier under Windows' mapping budget (#100), unknown switches named, the refusals, the checking tools https://github.com/rizagp/inferzero/commit/63d4318c7104659397dcd6803f816c1431374bf9
- 2026-11-28 [engine release rizagp/inferzero] 2026.11.28.01 2026.11.28.01 https://github.com/rizagp/inferzero/releases/tag/2026.11.28.01 | ## The RAM tier no longer runs a split model out of memory; unknown switches named  - **A split model's RAM tier stays under Windows' mapping budget** (#100). On Windows, every GPU counts all the RAM the GPUs map, so a split model's experts kept in RAM must fit one GPU's share. The automatic size no
- 2026-11-28 [engine release jesdga95/basalt] v0.6.0 Basalt 0.6.0 https://github.com/jesdga95/basalt/releases/tag/v0.6.0 | # 0.6.0  2026-11-28. Taken from `main`. Build from source: [building](https://github.com/jesdga95/basalt/blob/v0.6.0/docs/building.md), or take a release archive ([platforms](https://github.com/jesdga95/basalt/blob/v0.6.0/docs/platforms.md#release-archives)). Two models join: Google's Gemma 4 (the 2
- 2026-11-28 [engine jesdga95/basalt] single model: an unknown non-blank model name is served by the one model, not a 404 (#457) https://github.com/jesdga95/basalt/commit/feeb419ab52c87698d4e5eb842be19c84ce8bab1
- 2026-11-28 [engine jesdga95/basalt] inkling2: add --kv nvfp4 (E2M1 + E4M3/16) KV cache mode (#702) https://github.com/jesdga95/basalt/commit/76c3722c81d15325bc8e08695b9f1be2c41f79d6
- 2026-11-28 [engine jesdga95/basalt] feat: added support for text completions endpoint, GBNF grammar and more samplers at no performance cost (#655) https://github.com/jesdga95/basalt/commit/74b7d916c354f8198bfd5872986a5e2787d12a0e
- 2026-11-28 [engine jesdga95/basalt] community: add/update giveen RTX 5090 + 285K runs (23d0d815c2) https://github.com/jesdga95/basalt/commit/a6819bf81e2d6cf9796a4da9d285518efbcbde1b
- 2026-11-28 [engine jesdga95/basalt] Merge pull request #926 from giveen/bench/giveen-2026-11-28 https://github.com/jesdga95/basalt/commit/90dd7ac1e0ed8da95dd498b5b22c03c2453ab6cd
- 2026-11-28 [engine Niko1221/Strata] terminal: settings register regenerated (STRATA_INK_ADMIT_PROF, STRATA_INK_IQ_TG, STRATA_INK_PREFILL_MIN_SLOT, the new line numbers) https://github.com/Niko1221/Strata/commit/5c1c590574e80d023028840e1f02c1f43aa8a1da
- 2026-11-28 [engine Niko1221/Strata] release prep 0.1.71: strata-inkling 0.1.70 -> 0.1.71 (the three version strings of the inkling shape) https://github.com/Niko1221/Strata/commit/8db8753d55850a1e36cf61db19faf8f08fa90f30
- 2026-11-28 [engine Niko1221/Strata] inkling2(cuda): the fast prefill reduces the MoE output without atomics: the same tokens on every start for long prompts (STRATA_INK_5090_PF_ATOMIC=1 restores the old path) https://github.com/Niko1221/Strata/commit/90577e65a5c2632e1623c1e9ddab52146bc1f330
- 2026-11-28 [engine Niko1221/Strata] cuda: auto kv-offload only when the experts would not fit next to the K/V in VRAM (more than 16 slots, a card under 30 GiB) https://github.com/Niko1221/Strata/commit/ca536f2bb7866cc3e714b9e3706af0bd60163a7c
- 2026-11-27 [engine Niko1221/Strata] inkling2(cuda): the RTX 5090 C1 draft policy runs on a fixed cost model: the same greedy tokens on every server start https://github.com/Niko1221/Strata/commit/6cbe48e05b5a19452aea59573e19627742fe144e
- 2026-11-27 [engine Niko1221/Strata] inkling2 CUDA: the RCO tensor-core prefill kernels decode each weight block once for 8 token groups (STRATA_INK_IQ_TG), IQ4_NL down in the same kernel https://github.com/Niko1221/Strata/commit/93e5e3932a15fe0de1a4d8f8c4d83772e251965d

