# inferzero (idea source, pasted by owner 2026-11-20)
Open-source (Apache 2.0) LLM engine for Intel Arc, C++ on Level Zero, GGUF as is, Windows + Linux, no Python. Repo github.com/rizagp/inferzero, results rizagp.github.io/inferzero/results.html, CONTRIBUTING.md.
Claims (owner-measured): Qwen3.8 27B IQ3_S on one Arc Pro B70 pp 2,972 / tg 35.2 / tg+MTP 70.6; B60 24 GB pp 1,726 / tg 23.7 / MTP 51.6; B65 MTP 51.8. Qwen3.6 35B-A3B on B60 tg 82.4 (111.9 MTP). Batched decoding (`serverz --slots 4`) gives ~3x total tg with bit-identical output. CPU computes the RAM-resident part of a model that does not fit the card (27B on 12 GB B580: tg 7.1 -> 13.7, llama.cpp SYCL 11.4). Has results for 2 B50s and multi-GPU. Vs llama.cpp SYCL on B580: pp several times faster, tg about even (SYCL 3-9% ahead on small models).
Why it matters for B50: pp could be much higher than our SYCL engine; MTP numbers are large; CPU-compute of spilled weights is the same idea as our tiered spill. PURPOSE (owner 2026-11-20): this is RESEARCH ON WHAT TO IMPLEMENT in our own engine, NOT a side-by-side benchmark. Do not run it. Ideas only (Apache 2.0).

## Research result 2026-11-20 (Haiku read of README, architecture, lessons, before-after, xe2-tuning, CONTRIBUTING; no kernel source read)
Ranked ideas for our SYCL llama.cpp engine:
1. Batched multi-slot decoding, bit-identical (3x total tg for 4 chats on a B60). Weights read once per batch. Medium-high effort.
2. Draft-head speculative decoding verified exactly (verification rows must match decode kernels bit for bit; they found drift after ~40 tokens that way). We already do MTP; the idea to adopt is the exactness check.
3. Recorded command lists / batched submission (A770 on Windows 12.7->21.6 tok/s, no gain on B60): measure submit cost first. SYCL analogue = SYCL graphs. Medium.
4. GEMV layout regroup at load for aligned vector loads (Q8_0 GEMV 37->77 GB/s, IQ3_XXS 41->62); allocate the output head first (late allocation reads at half speed). Low-medium. Cheapest win to try.
5. Layer-major prefill with decode-once (dequant each matrix once per prompt; requantize Q4_K/Q5_K to int8 with per-16/32 scales, +0.05% ppl, Q4_K GEMM 6.1->8.8 TOPS). Medium.
6. XMX prompt GEMM with exact integer DPAS sums checked against DP4a at startup. High.
7. CPU computes RAM-resident layers, only activations cross PCIe (B580 27B 7.1->13.7 tok/s). Same idea as our tiered spill; medium-high.
8. Multi-GPU: layer split beats per-layer sums over slow links (our Gen4 x4 GPU1); MoE that fits one card runs faster unsplit (35B-A3B 40-46 alone vs 8.2 split on two B50s: matches our pairing policy).
Bandwidth limits they report: codebook quants (IQ3/IQ2) are compute-bound (~51-55 GB/s-equivalent vs ~62 for IQ4_XS/Q4_K); other CPU memory traffic cuts GEMV bandwidth ~20%; random small reads >1 GiB fall to ~21 GB/s. Their layout tricks do not always transfer (IQ3_S repack slower on B70).
Test practices to adopt: sha256 of dumped logits before/after every change; KL vs f32 reference (threshold 0.015); startup self-check of each fast kernel; speculative output must equal plain greedy; slot-isolation test; alternated A/B runs with idle gaps. Their numbers have 10-30% run-to-run variance and one-laptop bias.
Not read: QUEUE.md, docs/multi-gpu.md, features.md, CHANGELOG.md, any source file. Next step when someone implements: read zero/engine_slots.h, engine_drafters.h, engine_hostcpu.h, kernels/decode.cl for the actual designs.

## B50-specific numbers on their results page (2026-11-20, Haiku read; one tester, PCIe 3.0 x8 each, stock Unraid kernel, no GPU-to-GPU peer access)
- 1 x B50: Ornith 1.5 35B-A3B Q4_K_M pp ~1,670 / tg 40-46; Qwen3.6 35B-A3B Q4_K_M pp 1,715 / tg 46.8 (61% of experts on card); Gemma 4 26B-A4B QAT Q4_0 pp ~660 / tg 33-38.
- 2 x B50: Qwen3.6 35B-A3B split by expert: pp 1,460-1,494 / tg 63-67 (pp falls 13-15%); Qwen3.8 27B Heretic Q4_K_M tensor split: pp 975 (16.5K prompt) / tg 19.3-19.6, vs llama.cpp SYCL layer split ~290 pp / ~11 tg.
- Their earlier "8.2 tok/s split" figure was a first-token compile artefact.
- Compare ours (same hardware class): Qwen3.8-27B Q4 tensor split + MTP + q8_0 KV 26.3/25.3/23.1 tok/s at 1K/4K/14K; 128K passes. So our engine is already ahead of their 27B generation figure (19.5) and ~2x their llama.cpp SYCL baseline. Ideas worth testing for our MoE tier: split MoE by EXPERT across the two cards (their 35B-A3B 47 -> 65 tok/s) instead of by layer.
