## Models under test

| model | lab | released | licence | total / active | type | quant | GGUF GB | placement | image | load s | 4K decode t/s | 4K prefill t/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nemotron-lightning-30b | NVIDIA | 2026-08-01 | OpenMDW-1.1 | 31.6B / 3B | MoE hybrid Mamba | UD-Q4_K_XL | 25.5 | 2 GPUs, layer split 55/45 | llama-sycl:459ab1cd-combo-b50 | 22 | 39.58 | 1046.2 |
| muse-glimmer-30b | Meta | 2026-08-09 | Apache-2.0 | 29.6B / 29.6B | dense | UD-Q6_K_XL | 26.3 | 2 GPUs, layer split | llama-sycl:459ab1cd-combo-b50 | 21 | 8.11 | 467.9 |
| nanbeige43-33b | Nanbeige | 2026-10-24 | Apache-2.0 | 33.1B / 33.1B | dense | Q4_K_M (bartowski) | 20.8 | 2 GPUs, layer split | llama-sycl:459ab1cd-combo-b50 | 18 | 8.96 | 402.6 |
| granite42-30b | IBM | 2026-08-07 | Apache-2.0 | 29.3B / 29.3B | dense | Q4_K_M (lmstudio) | 17.7 | 2 GPUs, layer split | llama-sycl:459ab1cd-combo-b50 | 19 | 10.64 | 436.0 |
| axion-35b | Axion (ByteDance) | 2026-10-16 | Apache-2.0 | 35.1B / 3B | MoE (Qwen3.6 arch) | Q5_K_M (mradermacher) | 24.7 | 2 GPUs, layer split 55/45 | - | - | - | - |
| mellum21-12b | JetBrains | 2026-09-20 | Apache-2.0 | 12.1B / 2.5B | MoE, coding | Q8_0 | 12.9 | 1 GPU | - | - | - | - |
| nemotron-bolt-74b | NVIDIA | 2026-10-09 | OpenMDW-1.1 | 74.9B / 9B | MoE hybrid Mamba | UD-Q4_K_XL | 50.2 | tiered: 2 GPUs + 23.6 GB experts in RAM (31 GB cap) | llama-sycl:459ab1cd-combo-b50 | 36 | 16.84 | 442.0 |
| nemotron-bolt-e4b | NVIDIA | 2026-10-05 | OpenMDW-1.1 | 8.0B / 4B eff. | dense (Gemma-4 E4B arch) | UD-Q8_K_XL | 8.2 | 1 GPU | - | - | - | - |
| nemotron-dory-4b | NVIDIA | 2026-10-16 | OpenMDW-1.1 | 4B / 4B | dense looped/recurrent | Q5_K_M (nvidia) | 3.7 | 1 GPU | - | - | - | - |
| nemotron-super-120b | NVIDIA | 2026-10-12 | OpenMDW-1.1 | 124.5B / 12B | MoE hybrid Mamba | UD-IQ3_XXS | 59.8 | tiered: 2 GPUs + 34.6 GB experts in RAM/NVMe (31 GB cap) | - | - | - | - |
| qwen-agentworld-35b | Qwen | 2026-06-22 | Apache-2.0 | 34.7B / 3B | MoE, agentic | UD-Q4_K_XL | 22.3 | 2 GPUs, layer split 55/45 | - | - | - | - |
| north-mini-code | Cohere | 2026-06-05 | Apache-2.0 | 30.5B / 3B | MoE, coding | UD-Q4_K_XL | 19.3 | 2 GPUs, layer split 55/45 | - | - | - | - |
| gemma4-31b | Google | 2026-04-28 | Apache-2.0 | 31.3B / 31.3B | dense | UD-Q4_K_XL (QAT) | 17.3 | 2 GPUs, layer split | - | - | - | - |
| glm47-flash | Z.ai | 2026-01-19 | MIT | 31.2B / 3B | MoE (MLA) | UD-Q4_K_XL | 17.5 | 2 GPUs, layer split | llama-sycl:459ab1cd-combo-b50 | 15 | 24.59 | 1396.0 |
| olmo31-32b | AllenAI | 2025-12-10 | Apache-2.0 | 32.2B / 32.2B | dense, fully open | UD-Q4_K_XL | 19.6 | 2 GPUs, layer split | - | - | - | - |
| phi4-rv-15b | Microsoft | 2026-01-23 | MIT | 15.1B / 15.1B | dense, reasoning | q4_k (dranger003) | 9.7 | 1 GPU | - | - | - | - |
| qwen3-coder-next | Qwen | 2026-01-30 | Apache-2.0 | 79.7B / 3B | MoE hybrid, coding | UD-IQ4_XS | 38.4 | tiered: 2 GPUs + 12.8 GB experts in RAM (31 GB cap) | llama-sycl:459ab1cd-combo-b50 | 28 | 25.89 | 709.5 |
| mistral-small4-119b | Mistral | 2026-01-23 | Apache-2.0 | 119.4B / ~6B | MoE (MLA) | UD-IQ3_XXS | 42.8 | tiered: 2 GPUs + 17.8 GB experts in RAM (31 GB cap) | - | - | - | - |
| deepseek-v41-flash | DeepSeek | 2026-10-17 | MIT | 763B / ~16B | MoE | UD-IQ1_S (smallest) | 233 | tiered: 2 GPUs + experts mmapped from NVMe (31 GB cap) | - | - | - | - |
| lfm3-1.7b | Liquid AI | 2026-10-23 | LFM-1.0 | 1.73B / 1.73B | dense tri-hybrid (conv+SWA+global) | Q8_0 (LiquidAI) | 1.85 | 1 GPU | - | - | - | - |
| lfm3-omni-2b | Liquid AI | 2026-10-21 | LFM-1.0 | 2.17B (incl. encoders) / ~1.7B LM | dense tri-hybrid, omni (text path only) | Q8_0 (LiquidAI) | 1.85 | 1 GPU | - | - | - | - |
| gemma4-26b-a4b-ud | Google | 2026-04-28 | Apache-2.0 | ~26B / ~4B | MoE | UD-Q4_K_XL | ~16 | 2 GPUs, layer split | llama-sycl:459ab1cd-combo-b50 | 6 | 37.08 | 1382.5 |

## Pass 1 (P1, thinking off): new models next to the existing ones

Scores in %. P1 mean = mean of the 9 P1 tasks; a missing or errored task counts 0 and the mean gets a `*`.

| model | mmlu_pro | gpqa | ifeval | svg_art | math | math_tools | humaneval | humaneval_tools | mbpp | **P1 mean** | reasoning | coding | tools | 4K tg t/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ornith-122b (existing: Ornith-1.5-122B UD-Q3_K_XL tiered) | 90.0 | 62.5 | 100.0 | 100.0 | 100.0 | 80.0 | 80.0 | 100.0 | 100.0 | **90.3** | 84.2 | 93.3 | 90.0 | - |
| gemma4-12b (existing: Gemma4-12B) | 90.0 | 50.0 | 100.0 | 100.0 | 100.0 | 80.0 | 93.3 | 87.5 | 100.0 | **89.0** | 80.0 | 93.6 | 83.8 | - |
| q35-9b (existing: Qwen3.5-9B) | 60.0 | 37.5 | 100.0 | 100.0 | 100.0 | 100.0 | 86.7 | 87.5 | 100.0 | **85.7** | 65.8 | 91.4 | 93.8 | - |
| q36-35b-a3b (existing: Qwen3.6-35B-A3B UD-Q4_K_XL) | 60.0 | 37.5 | 93.1 | 100.0 | 100.0 | 100.0 | 93.3 | 87.5 | 100.0 | **85.7** | 65.8 | 93.6 | 93.8 | - |
| q38-27b-q6 (existing: Qwen3.8-27B UD-Q6_K_XL) | 60.0 | 37.5 | 100.0 | 100.0 | 100.0 | 100.0 | 93.3 | 87.5 | 90.0 | **85.4** | 65.8 | 90.3 | 93.8 | - |
| ~~gemma4-26b-a4b~~ (dropped, historical) | 70.0 | 75.0 | 93.1 | 100.0 | 100.0 | 30.0 | 86.7 | 75.0 | 100.0 | **81.1** | 81.7 | 87.2 | 52.5 | - |
| nemotron-bolt-74b | 50.0 | 25.0 | 100.0 | 100.0 | 100.0 | 90.0 | 86.7 | 75.0 | 100.0 | **80.7** | 58.3 | 87.2 | 82.5 | 16.84 |
| qwen3-coder-next | 40.0 | 37.5 | 93.1 | 100.0 | 80.0 | 100.0 | 86.7 | 87.5 | 100.0 | **80.5** | 52.5 | 91.4 | 93.8 | 25.89 |
| gemma4-26b-a4b-ud | 80.0 | 50.0 | 93.1 | 87.5 | 100.0 | 40.0 | 93.3 | 50.0 | 100.0 | **77.1** | 76.7 | 81.1 | 45.0 | 37.08 |
| glm47-flash | 50.0 | 37.5 | 89.6 | 100.0 | 90.0 | 60.0 | 86.7 | 75.0 | 100.0 | **76.5** | 59.2 | 87.2 | 67.5 | 24.59 |
| nanbeige43-33b | 80.0 | 62.5 | 93.1 | - | 40.0 | 90.0 | 86.7 | 87.5 | 90.0 | **70.0*** | 60.8 | 88.1 | 88.8 | 8.96 |
| heretic-9b (existing: Heretic-9B) | 40.0 | 25.0 | 93.1 | 12.5 | 90.0 | 80.0 | 73.3 | 87.5 | 80.0 | **64.6** | 51.7 | 80.3 | 83.8 | - |
| nemotron-lightning-30b | 60.0 | 12.5 | 82.6 | 37.5 | 90.0 | 30.0 | 80.0 | 87.5 | 100.0 | **64.5** | 54.2 | 89.2 | 58.8 | 39.58 |
| q38-27b (existing: Qwen3.8-27B (Q4, P1 incomplete)) | 90.0 | 37.5 | 86.1 | 100.0 | 90.0 | - | - | - | - | **44.8*** | 72.5 | 0.0 | 0.0 | - |
| muse-glimmer-30b | 50.0 | 37.5 | 93.1 | 87.5 | 100.0 | - | - | - | - | **40.9*** | 62.5 | 0.0 | 0.0 | 8.11 |
| granite42-30b | 40.0 | 37.5 | 93.1 | 100.0 | - | - | - | - | - | **30.1*** | 25.8 | 0.0 | 0.0 | 10.64 |

## Group D (agentic)

| model | bfcl | minifix | browse | desk_a11y | D mean |
|---|---|---|---|---|---|
| ornith-122b | 80.0 | 100.0 | 100.0 | 100.0 | 95.0 |
