## Candidates considered (HF, checked 2026-11-11; vendor-reported scores from each model card)

Sizes are the unsloth GGUF totals. "Expert bytes/token" = routed experts read per decoded token at that quant
(active experts x expert size), which is what has to come out of VRAM/RAM/NVMe for every token.
Arch column: supported by our llama.cpp build 11804 (image dfd8e9bfdc67)?

### MoE

| model (release) | total / active | quant -> size | expert bytes/token | arch in 11804 | headline scores (vendor) |
|---|---|---|---|---|---|
| **Ornith-1.5-122B** (2026-10-21, MIT) | 122B / ~10B (256 exp, 8+1 shared), Qwen3.5-MoE arch, MTP head | UD-Q4_K_XL 79.7 GB, UD-Q3_K_XL 59.8 GB, UD-IQ3_XXS 49.5 GB | ~2.1 GB (Q4_K_XL), ~1.6 GB (Q3_K_XL) | yes (qwen35moe) | SWE-bench Verified 84.5, SWE-Pro 76.9, TerminalBench 2.1 81.2, HLE 37.7 (no tools) / 48.0 (tools), BrowseComp 78.5, Toolathlon 70.8 |
| Qwen3.8-Flash-Next (2026-11-07) | 125B / 6B + 51B n-gram embeddings | UD-Q4_K_XL 111 GB, IQ4_XS 94 GB (IQ1_S 66 GB already tested) | ~1.4 GB (Q4) | yes (qwen4exp) | GPQA-D 91.7, LCB v6 91.9, HLE 35.9, SWE-Pro 62.5, Toolathlon 73.5, IFBench 81.3 |
| Nemotron-3.5-Super-VL-120B-A12B (2026-10-15) | 120B / 12B hybrid Mamba | UD-Q4_K_XL 86.9 GB | ~6 GB | yes (nemotron_h_moe) | GPQA-D 89.5, LCB 88.2, SWE-V 71.1, HLE 31.8 |
| Laguna-S-2.1 (2026-07-27) | 118B / 8B, coding-specialised | UD-Q4_K_XL 73.4 GB | ~2.5 GB | yes (laguna) | coding/agentic only (TerminalBench, SWE-Pro) |
| DeepSeek-V4-Flash-0731 (2026-07-31) | 284B / 13B | UD-Q4_K_XL 155 GB | ~5 GB | yes (deepseek4) | TerminalBench 2.1 82.7, HLE (tools) 50.8, BrowseComp 80.2 |
| Inkling-Small (2026-07) | 276B / 12B | UD-Q4_K_XL 163 GB | ~5 GB | no | GPQA-D 89.5, AIME26 95.5, SWE-V 80.2 |
| GLM-5.3-Flash (2026-10-05) | 320B / 18B | UD-Q4_K_XL 200 GB, IQ4_XS 157 GB | ~9 GB | no (glm5-next upstream only) | "approaches Opus 4.8 on coding" |
| MiniMax-M3.1-Flash (2026-10-26) | 428B / 23B | UD-Q4_K_XL 249 GB, IQ3_S 176 GB | ~12 GB | no (minimax-m3 upstream only) | HLE 43.4, DeepSWE 73.7 |
| DeepSeek-V4.1-Flash-1017 (2026-11-02) | ~544B | UD-IQ1_S 233 GB | - | no (deepseek41 upstream only) | too big |

### Dense

| model (release) | params | quant -> size | arch | headline scores (vendor) |
|---|---|---|---|---|
| **Qwen3.8-27B** (2026-08, unsloth refresh 2026-11-10) | 27B + MTP head, vision | UD-Q6_K_XL 25.3 GB, Q8_K_XL 31.5 GB | yes (qwen35) | GPQA-D 89.2, LCB v6 90.3, HLE 30.8, TerminalBench 73.0, SWE-Pro 61.7, OSWorld-Verified 84.3, WebArena-Verified 64.8 |
| Nanbeige4.3-33B (2026-10-24) | 33B, text only, Llama arch | Q8_0 ~35 GB (bartowski) | yes | TerminalBench 80.9, DeepSWE 65.5, SWE-Pro 60.3, GPQA-D 89.5, AIME26 95.2 |
| Arete-27B (NousResearch, 2026-11-06) | Qwen3.8-27B SFT (de-biasing, Inkling teacher) | - | yes | no capability gains claimed |
| Gemma-4-31B (2026-07) | 31B | - | yes | older; GPQA-D 91.3 but weak agentic (TerminalBench 47.2) |

Reference: Qwen3.6-35B-A3B (current best fitting model): MMLU-Pro 86.1, GPQA 85.5, HLE 24.3, LCB v6 80.7, SWE-V 75.0, TerminalBench 2.0 41.6.

### Pick
- MoE: **Ornith-1.5-122B**. Strongest of the new ~120B MoEs on the agentic/coding/HLE columns (beats Flash-Next on SWE-V,
  SWE-Pro, HLE, NL2Repo, BrowseComp; ties on TerminalBench/Toolathlon), supported arch, MIT, and at Q3-Q4 its experts
  (55-75 GB) can be tiered over 2x16 GB VRAM + the ~28 GB RAM tier we may use. Flash-Next was already characterised
  by the Strata/llama.cpp work at IQ1_S-IQ3_S. The 280B+ class needs 5-12 GB of expert reads per token: with ~2/3 of
  that coming off NVMe at a few GB/s that is <1-2 t/s, not usable.
- Dense: **Qwen3.8-27B** at UD-Q6_K_XL: fits both cards fully (no RAM tier needed) and has vision + MTP; best
  computer-use/browsing numbers of the dense set. Nanbeige4.3-33B is stronger on terminal agents but text-only and
  would need ~3 GB in RAM at Q8.
