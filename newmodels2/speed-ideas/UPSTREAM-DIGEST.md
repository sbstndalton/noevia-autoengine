# Upstream digest (since 2026-11-29, generated 2026-11-29 20:01Z; 17 new, 21 total)

Triage rule (owner): for each NEW item that could help our B50 speed work (SYCL kernels, MTP/speculative, MoE/expert cache, KV, quant reorder, Level Zero/IGC/oneDNN, new engines' tricks), decide quickly: try it (build on N5, 49152-token screen, token parity), adopt if it helps, record the verdict in UPSTREAM-LOG.md.

## NEW
- 2026-11-29 [llama.cpp/src] models : add MiniCPM5 MoE support (#32644) https://github.com/ggml-org/llama.cpp/commit/e18d1b21505423004e48b85403e3c699407e97c1
- 2026-11-29 [llama.cpp/src] gemma4 : fix 12B model size label (#33275) https://github.com/ggml-org/llama.cpp/commit/db1165480c214ae0634bb6ad8a6ddc3783f6022b
- 2026-11-29 [llama.cpp release] b12847 https://github.com/ggml-org/llama.cpp/releases/tag/b12847
- 2026-11-29 [llama.cpp release] b12846 https://github.com/ggml-org/llama.cpp/releases/tag/b12846
- 2026-11-29 [llama.cpp release] b12845 https://github.com/ggml-org/llama.cpp/releases/tag/b12845
- 2026-11-29 [engine jesdga95/basalt] qwen35moe: report the model as Qwen3.6-35B-A3B https://github.com/jesdga95/basalt/commit/b6eaf9fc2eacb34cf5b5c7005aa53d1e2dc0355a
- 2026-11-29 [engine jesdga95/basalt] docs: name the Qwen3.6-35B-A3B pack on its precision page and drop the stale quality table https://github.com/jesdga95/basalt/commit/8c6bee4e2068ce90adbaf03ac0fb9306bf7b2aef
- 2026-11-29 [engine jesdga95/basalt] docs: name the 35B-A3B model Qwen3.6-35B-A3B and add it to the README https://github.com/jesdga95/basalt/commit/e2c64f56e759026047431cf189e3f745b3266808
- 2026-11-29 [engine jesdga95/basalt] docs: drop the distilled model's wikitext numbers from the qwen35moe precision page https://github.com/jesdga95/basalt/commit/0839e8ae9c07629d28b63139b038f0c0eb39215f
- 2026-11-29 [engine jesdga95/basalt] docs: Qwen3.6-35B-A3B speed on an RTX 5090 https://github.com/jesdga95/basalt/commit/7bc7fc5ffa00604af936804191045ff5e81ce490
- 2026-11-29 [engine jesdga95/basalt] docs: Qwen3.6-35B-A3B quality against BF16 on the quality suite, and a tighter precision page https://github.com/jesdga95/basalt/commit/cc45207c8ce831d86f4fe7e7fa0bcd616b30cd49
- 2026-11-29 [engine jesdga95/basalt] convert: read the official Qwen3.6-35B-A3B checkpoint (its tokenizer split, vision config and MTP tensors) https://github.com/jesdga95/basalt/commit/5bda2d2774fe1a5aa24a08cd3d99ac80df81ec3e
- 2026-11-29 [engine jesdga95/basalt] community: refresh Inkling 2 Mini RTX 5080 run (#999) https://github.com/jesdga95/basalt/commit/809e8ab196ea63294fe5c7a9a43d8ac308ab28a2
- 2026-11-29 [engine jesdga95/basalt] community: add Inkling 2 Mini RTX 5080 run (#997) https://github.com/jesdga95/basalt/commit/20503dba632644ac98784297dcfd65de0d84e3da
- 2026-11-29 [engine jesdga95/basalt] community: Zigenzag's RTX 5080 Qwen3.8-Flash-Next NVFP4 row, 157.3 tok/s decode (280 W) (#989) https://github.com/jesdga95/basalt/commit/d8198520eaae5143bdfa88531ea7b290b41bae48
- 2026-11-29 [engine jesdga95/basalt] Merge pull request #998 from jesdga95/qwen36-docs https://github.com/jesdga95/basalt/commit/d208daf9520f80f121ca0d53beb56512e8257d91
- 2026-11-29 [engine jesdga95/basalt] Merge pull request #1001 from jesdga95/qwen36-speed https://github.com/jesdga95/basalt/commit/6f5b810548e9b3c55020f533c86bd5f51bdc7d9b

## ALREADY SEEN
- 2026-11-29 [stack intel/llvm] nightly-2026-11-29 DPC++ daily 2026-11-29 https://github.com/intel/llvm/releases/tag/nightly-2026-11-29 | Daily build 2026-11-29
- 2026-11-29 [engine jesdga95/basalt] community: add Hunting4you UD-IQ2_XS + BF16 engram Flash-Next run (RTX 5070 Ti Laptop) (#957) https://github.com/jesdga95/basalt/commit/8ae27925280017975188073d99f486591e1adc19
- 2026-11-29 [engine jesdga95/basalt] ci: /ask answers a question about a pull request in review.yml (#950) https://github.com/jesdga95/basalt/commit/065457b1cca96138518c941a0007b33466c90a1f
- 2026-11-29 [engine jesdga95/basalt] Merge pull request #942 from Icehunter/qwen35moe-fp4-prefill https://github.com/jesdga95/basalt/commit/f9b29ea36f485154a81730fe223eb18a5791acce

