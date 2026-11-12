# Engine iterations (one line per step: change, before -> after, keep/revert)

| when | step | change | model | tg before -> after | pp before -> after | RAM peak GB | VRAM GiB | quality | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 2026-11-12T09:37Z | 000-baseline | stock combo image, planner config, both GPUs (combo) | 7-9B | - -> 42.5 | - -> 1208.7 | 11.46 | [] | - smoke 7 | baseline |
| 2026-11-12T09:37Z | 000-baseline | stock combo image, planner config, both GPUs (combo) | MoE 20-40B | - -> 32.8 | - -> 915.4 | 17.67 | [] | - smoke 10 | baseline |
| 2026-11-12T09:37Z | 000-baseline | stock combo image, planner config, both GPUs (combo) | flagship SSD-tiered | - -> 17.5 | - -> 389.1 | 33.29 | [] | - smoke 8 | baseline |
| 2026-11-12T09:37Z | 000-baseline | stock combo image, planner config, both GPUs (combo) | tier-test MoE | - -> 28.2 | - -> 1201.7 | 18.85 | [] | - smoke 8 | baseline |
| 2026-11-12T09:38Z | 001-inferssd-stock | stock InferSSD SSD reader (experts on CPU sink) vs llama.cpp n-cpu-moe (inferssd-stock) | flagship SSD-tiered | - -> - | - -> - | None | [] | - smoke None | draft: launch config error, nothing measured, pass refunded (crit draft rule); re-run queued |
| 2026-11-12T09:38Z | 002a-sink-cpu | SSD sink, VRAM tier off (budget 0): every expert on CPU (ae-tier) | tier-test MoE | - -> - | - -> - | None | [9.68, 6.47] | - smoke None | draft: launch config error, nothing measured, pass refunded (crit draft rule); re-run queued |
| 2026-11-12T09:38Z | 002b-sycl-tier | SYCL VRAM expert tier stage A, 6 GiB budget (decode on GPU0) (vs 002a: same engine, tier off) (ae-tier) | tier-test MoE | - -> - | - -> - | None | [9.68, 6.47] | - smoke None | draft: launch config error, nothing measured, pass refunded (crit draft rule); re-run queued |
| 2026-11-12T10:57Z | 002a-sink-cpu | SSD sink, VRAM tier off (budget 0): every expert on CPU (ae-tier) | tier-test MoE | - -> - | - -> - | None | [9.68, 6.47] | - smoke None | draft: GLM-4.7 (deepseek2) refused by the SSD sink, nothing measured, pass refunded; tier test moved to a qwen35moe model |
| 2026-11-12T10:58Z | 002b-sycl-tier | SYCL VRAM expert tier stage A, 6 GiB budget (vs 002a) (ae-tier) | tier-test MoE | - -> - | - -> - | None | [9.68, 6.47] | - smoke None | draft: GLM-4.7 (deepseek2) refused by the SSD sink, nothing measured, pass refunded; tier test moved to a qwen35moe model |
