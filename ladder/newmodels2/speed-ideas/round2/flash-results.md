### 1. Flash-Next IQ3_XXS external MTP

Kept depth 2 with automatic draft placement and the default zero cutoff. The named config `evals/models/ladder-speed2-flash-d2.conf` passed its own smoke, both timings, and the 128K recall check. Job 0800-speed2-19b recalled 10/10 at 116,878 input tokens with f16 GPU KV, 134.9 prefill tok/s, and 14.85 decode tok/s. GPU0 used 3,628 MiB in the guard samples. The image was `autoengine-llama:5f60181-master` (image ID `c851866569a380f29e715d398bc413fff59dc7c0c38622b0a4c3ccbd449c18a2`), with the existing external Q4_K_M-trained MTP head. No engine changes were needed.

All 32K timing arms emitted 96 tokens on each of nine cold raw completions, three prompts at each size. Values below are medians at 1,024 / 4,096 / 14,336 input tokens. Acceptance pools three requests at each size. Exactness is full native-token identity against the first depth-2 capture.

| Arm | Prefill tok/s | Decode tok/s | Accepted / drafted at 1K, 4K, 14K | Exact |
|---|---|---|---|---:|
| Plain greedy | 202.73 / 208.23 / 210.79 | 14.67 / 14.65 / 14.07 | — | 3/9 |
| Depth 1 | 152.80 / 202.49 / 196.47 | 18.10 / 19.09 / 16.71 | 129/156, 130/152, 123/160 | 2/9 |
| Depth 2, initial | 128.25 / 181.24 / 194.70 | 18.09 / 19.96 / 17.74 | 168/231, 172/224, 163/239 | 9/9 |
| Depth 2, repeat | 175.90 / 200.84 / 194.15 | 19.76 / 20.57 / 18.01 | 168/231, 172/224, 163/239 | 9/9 |
| Depth 3 | 165.28 / 204.93 / 195.72 | 18.48 / 20.59 / 18.36 | 184/298, 189/282, 183/294 | 1/9 |
| Depth 4 | 155.29 / 198.19 / 192.84 | 20.17 / 19.37 / 17.49 | 202/322, 195/348, 194/354 | 1/9 |
| Depth 2, p-min 0.25 | 160.01 / 201.03 / 194.39 | 19.33 / 20.42 / 18.62 | 168/231, 171/223, 164/236 | 8/9 |
| Depth 2, p-min 0.70 | 159.92 / 202.73 / 196.56 | 20.32 / 20.05 / 18.31 | 150/160, 150/159, 144/161 | 5/9 |
| Depth 2, draft on GPU0 | 159.74 / 199.08 / 195.21 | 20.55 / 21.06 / 18.22 | 172/224, 171/223, 165/238 | 1/9 |
| Depth 2, draft on GPU1 | 160.15 / 198.79 / 193.16 | 19.93 / 20.40 / 18.50 | 166/234, 168/230, 165/234 | 0/9 |

- Existing depth-2 MTP gained 23–35% at 1K, 36–40% at 4K, and 26–28% at 14K versus the matched plain model. The ladder's roughly 6 tok/s plain result is from a different workload. Both MTP depth-2 launches emitted the same IDs and had identical acceptance counts.
- Depth 1 lost at every paired 4K/14K prompt. Depth 3 gained only 0.1% at 4K and 1.9% at 14K against the closing depth-2 medians. Depth 4 gained at 1K and lost at 4K and 14K. The 0.25 cutoff barely altered proposal counts; the 0.70 cutoff raised acceptance to 89–94% with fewer proposals and had mixed speed changes. The native flag `--spec-draft-p-split` has a parser but no consumer in the checked source.
- GPU0 and GPU1 pins used `--spec-draft-device SYCL0|SYCL1 --spec-draft-ngl all` with the same 1,536 MiB planning cushion and 4,500 MiB GPU0 guard. The pins finished at 3,954 and 3,186 MiB of GPU0 VRAM respectively, versus 4,219 MiB for automatic placement. GPU0 was faster than GPU1 at 4K; GPU1 was faster at 14K. The cushion also changes trunk fit versus the automatic arm. Both pins changed most token sequences. No placement or depth/cutoff change cleared both the speed and exact-token tests.
- Jobs 0800-speed2-10a through 19b all passed. Per-prompt paired rates, acceptance and exactness are in `round2/flash-timing.md`, with config, server logs, and token JSON under `round2/results/`. The native token test extensions are committed locally at `5991c590` on `speed-ideas-2`.
