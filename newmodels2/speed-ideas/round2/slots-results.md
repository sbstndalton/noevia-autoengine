### 3. Multi-slot concurrent decode

Keep one slot as the Noevia default for both models. Two slots occasionally raised total cold-output throughput on 4K prompts, but the gains were small or inconsistent and per-request latency and token identity deteriorated. Four slots stalled earlier requests further. Both two- and four-slot allocations passed the GPU0 limit.

All arms ran on `autoengine-llama:5f60181-master`, with 131,072 context tokens allocated and MTP depth 2. The 27B used its 8150:14255 tensor split with q8_0 KV. Flash-Next used the selected auto-placement conf with its original trunk fit target and f16 KV. Four distinct prompts at each size were run individually, in two simultaneous pairs, and in one simultaneous group of four. All requests emitted 128 tokens. The client compared native token IDs with each prompt's isolated reference. The server reported per-slot decode rates. Aggregate decode is estimated from the first to last decode interval, which includes stalls when another slot is processing a prompt. Wall throughput divides the total generated tokens by the whole cold request wave.

| Model | Slots | Per-slot decode tok/s range at 4K / 14K | Aggregate decode tok/s at 4K / 14K | Aggregate wall tok/s at 4K / 14K | Exact token IDs |
|---|---:|---:|---:|---:|---:|
| 27B | 1 | 24.47–26.52 / 23.19–25.14 | median 24.69 / 23.93 | median 7.35 / 2.58 | Reference |
| 27B | 2 | 10.65–22.94 / 3.27–19.93 | 21.30–28.36 / 6.33 | 8.03–9.29 / 2.61–2.95 | 4/8 |
| 27B | 4 | 3.81–14.02 / 1.09–16.18 | 14.61 / 4.15 | 9.61 / 2.99 | 5/8 |
| Flash-Next | 1 | 18.39–21.15 / 18.03–20.68 | median 19.44 / 19.59 | median 4.00 / 1.50 | Reference |
| Flash-Next | 2 | 4.71–13.72 / 1.47–13.88 | 9.11–9.41 / 2.86–2.96 | 3.55–4.64 / 1.48–1.49 | 1/8 |
| Flash-Next | 4 | 1.60–8.39 / 0.48–10.28 | 6.10 / 1.83 | 4.07 / 1.40 | 0/8 |

Each of the stress waves completed with 114,688 total input tokens, 57,344 per slot at two and 28,672 per slot at four, plus 32 output tokens per slot. These waves measure load and capacity. The standard-size waves provide the isolated token comparisons.

| Model | Slots | Context per slot | GPU0 VRAM sampled at end | Guard limit | Stress result |
|---|---:|---:|---:|---:|---|
| 27B | 1 | 131,072 | 9,060 MiB | 10,240 MiB | Baseline |
| 27B | 2 | 65,536 | 9,069 MiB | 10,240 MiB | 2/2 complete |
| 27B | 4 | 32,768 | 9,313 MiB | 10,240 MiB | 4/4 complete |
| Flash-Next | 1 | 131,072 | 3,634 MiB | 10,240 MiB | Baseline |
| Flash-Next | 2 | 65,536 | 4,099 MiB | 10,240 MiB | 2/2 complete |
| Flash-Next | 4 | 32,768 | 4,157 MiB | 10,240 MiB | 4/4 complete |

All smokes and measurements passed in jobs 0800-speed2-31a through 38b. Every per-request timing, draft count and token sequence is recorded in `round2/results/ladder-speed2-*-slots*/timing-first/slots.json`. The complete per-slot tables and first mismatches are in `round2/dense-slots.md` and `round2/flash-slots.md`. Captures used the slot client in commit `5991c590`.
