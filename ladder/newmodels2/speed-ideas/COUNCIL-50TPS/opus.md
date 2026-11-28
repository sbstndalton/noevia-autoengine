# Council 50 tok/s — Opus member: system bounds and roadmap (2026-11-24)

Sources: RESULT-neon.md sections 25j, 25k (TIMELINE=3), 25t, 25u, 25v, 25n, 25r, 25p, 25q, 26a-26d; RESULT-weights.md sections 1-3; CODE-READ/arcint.md, strata-hotrod.md. Arithmetic is mine; "est" = estimate.

## 0. First, fix the yardstick
- "ms/pass" in the logs is the verify pass only. All-in cost per pass = 1000 x tokens/pass / tg. Champion 25j: 1000 x 3.59 / 25.28 = **142 ms all-in** (124.6 verify + 14.8 draft + ~3 sampling/other).
- Targets at 3.59 tokens/pass all-in: 30 tok/s = 120 ms, 35 = 103 ms, 40 = 90 ms, **50 = 72 ms**. At 4.0 tokens/pass, 50 tok/s = 80 ms.
- Acceptance noise is large on 64-token runs: same build gives len 3.16 to 3.75 (25u, 25m). 25u cache2800 had the lowest verify ms (115.1) but lower tg (23.80) because len fell to 3.16. Rank engine changes on verify ms/pass + token SHA, and only confirm tg on >=256 decode tokens. Otherwise we keep/drop on noise.

## 1. Per-pass budget (champion, from 25k TIMELINE=3, rows=5, wall 116.1 ms; plus 25j draft)
| term | ms | kind of bound | floor (my arithmetic) |
|---|---:|---|---|
| GPU wait (dense+attention+GPU experts, both cards) | 70.2 | **latency/occupancy bound** (runs at ~35-40% of bandwidth) | dense 3.6 GiB/token read once per pass (RESULT-weights s3) = 3.87 GB / 224 GB/s = 17.3 ms if on one card; GPU experts: ~35 unique experts/layer at 5 rows (10 + 4 x ~6.4 new, from 36.5% prev-token overlap) x 48 x 1.75 MB = 2.9 GB/pass, 64% on GPU = 1.9 GB = 8.4 ms. **GPU floor ~26 ms** |
| CPU experts | 22.0 | **DDR5 bandwidth bound** (1.05 GB in 22 ms = 48 GB/s, ~55% of DDR5-5600 dual-channel 89.6 GB/s peak) | 1.05 GB / ~75 GB/s practical = **~14 ms**; AVX-VNNI IQ-dot compute is not the limit at 8 P-cores (21i/D26: 8 threads beat 16) |
| host launch | 18.5 | **CPU-side latency bound** (thousands of small SYCL submits) | ~2-3 ms with recorded command lists / graphs |
| tail wait + d2d + upload + h2d + pf | ~5.2 | latency | activations are ~100 KB/pass: PCIe bandwidth floor <0.1 ms; each GPU<->CPU hand-off ~20-50 us x ~45 layers (94% of layer-passes have a CPU expert, 25t) = 1-2 ms floor, but today they serialise the GPU |
| draft (MTP head on GPU1, 4 steps) | 14.8 | latency (2.4 ms/step, 1.8 of it tail wait, 25k) | ~1 ms/step -> ~5 ms |
| **sum** | ~130 verify-timeline / 142 all-in | | **ideal overlapped floor: max(GPU 26, CPU 14) + launch 3 + draft 5 = ~35-40 ms/pass = ~90-100 tok/s** |

Key reading: CPU (22) and GPU (70) are **added, not overlapped** in the timeline. That is why moving experts *off* the GPU (25u U-curve 134.6 -> 115.1 ms) helped: the GPU path is slow per byte, not the CPU. The U-curve is a symptom of inefficient GPU MoE kernels + serial hand-off, not a real optimum.

## 2. Speculative decoding limits
- Acceptance by position (26a log): 0.889 / 0.722 / 0.50 / 0.333 -> expected tokens/pass = 1 + 2.44 = 3.44 (25j measured 3.59). Perfect draft at n_max 4 = 5.0 tokens/pass: hard ceiling +39%.
- Extra width costs: each extra verify row adds ~6.4 new unique experts/layer = ~0.54 GB/pass. Measured: nmax5 +8.5 ms verify for +0.28 at pos 5 (25n vs 25m q8 baseline 134.6 -> 143.1); nmax6 +23.8 ms for pos6 0.12. Break-even needs a new position to accept > ms_added/ms_pass x tokens/pass = 8.5/134.6 x 3.59 = 0.23; pos5 at 0.28 is marginal, pos6 is a loss. **n_max 4 is right until per-row cost falls.**
- Tree verification (e.g. 2 branches at pos 1-2, 8 rows): est +0.3-0.5 tokens/pass for +12-18 ms today -> roughly neutral now; becomes a win (+8-12%) only after GPU MoE cost per row drops (stage B).
- Better head: raising pos-3/4 acceptance to 0.65/0.50 (bigger/untrimmed MTP or self-distilled head) = 3.9 tokens/pass, +9%, exact (verification keeps output identical). Effort: training, not engine.
- Draft cost 14.8 ms is 10% of the pass: graph-capture the 4 MTP steps on GPU1 and drop the per-step tail wait -> ~6 ms (-9 ms, +6%).

## 3. Ranked roadmap (all exact = token-SHA parity unless flagged)
| # | item | saves (all-in ms) | effort | depends | first 49K early-abort screen |
|---|---|---:|---|---|---|
| **Stage A -> ~30 tok/s (need 142 -> 120)** |
| A1 | **Overlap CPU cold experts with GPU work in the same layer** (launch CPU miss experts as soon as router top-k is known; GPU does hot experts + next ops; add CPU result at layer end in fixed order) | 12-18 | M | none | TIMELINE=3: `cpu` term no longer additive (wall - gpu_wait drops >=10 ms); SHA match |
| A2 | Record/replay SYCL command lists (per verify width 1..5) / L0 immediate cmdlists to cut `launch` 18.5 | 8-14 | M | none | TIMELINE `launch` <8 ms |
| A3 | Draft graph capture + no tail-wait per MTP step | 6-9 | S-M | none | draft dur <9 ms/pass |
| A4 | Fix 26a/26d DECODE_FRAC (337/362 ms = bug, probably per-pass cache rebuild/swaps); once fixed gives the 25u 115-ms point with full prefill cache | 5-9 | S | none | verify ms <=118 with pp >=180 |
| **Stage B -> ~35-40 tok/s (need 103 -> 90)** |
| B1 | arcint-style pinned host miss pool + GPU polling (CODE-READ/arcint.md M1/M2): no per-layer graph split at all | 8-15 | L | A1, 28 GiB malloc_host test | arcint M0 ping-pong median <30 us; then TIMELINE splits -> 0 |
| B2 | Batched-unique-expert MoE MMV for 5 rows (each expert read once for all rows that hit it; IQ-SLM path) + fused norm/router/top-k | 15-25 | L | none | GPU wait <55 ms |
| B3 | Balance dense work across both cards (GPU1 holds only draft + 3.8 GiB cache) | 5-10 | M | B2 | per-card gpu_wait balanced |
| B4 | With B2 done, revisit nmax5 / small tree | +5-10% tok | S | B2 | acc len >3.9 at same ms |
| B5 | Better MTP head (training) | +8-9% tok | L | none | offline acceptance replay |
| B6 *lossy opt-in* | hc_* BF16 -> Q8_0 at load (RESULT-weights #4) | 3-5 | S | none | KL check; **quality risk low (0.6-0.7% rel RMSE) but breaks parity** |
Stage A totals ~30-45 ms -> 97-112 ms all-in = **32-37 tok/s**. Stage B adds ~25-45 ms -> 70-85 ms = **42-51 tok/s on paper**; my realistic expectation is **~38-42 tok/s** (kernels rarely reach >70% of floor on Arc; arcint got +52% from M1 on its own different baseline).

## 4. What 50 tok/s actually takes
Need **72 ms all-in at 3.59 tokens/pass** (or 80 ms at 4.0). Floor is ~35-40 ms, so it is not physically blocked, but it needs Stage A+B at ~75% efficiency *and* a better head. The robust route is all experts on GPU (no CPU experts, no hand-offs).

Model-size arithmetic (experts 40.0 GiB at current mix, avg ~2.86 bpw over ~120B expert params; RESULT-weights s1):
| expert quant | expert GiB | + dense 4.4 + f16 KV 262K ~6 + draft 2.3 + buffers ~3 | fits 2x B50 (32 GiB, minus production share on GPU0)? | quality risk |
|---|---:|---:|---|---|
| current (IQ3_XXS mix) | 40.0 | ~55.7 | no | none (exact) |
| IQ2_XS (2.31) | 32.3 | ~48 | no | moderate: est +3-6% PPL, coding/recall weaker |
| IQ2_XXS (2.06) | 28.8 | ~44.5 | no | moderate-high: est +6-10% PPL |
| IQ1_M (1.75) | 24.5 | ~40 | no | **high**: est +15-30% PPL; not acceptable for Noevia |
(KV ~6 GiB derived from 25t: -c 65536 freed 4.5 GiB, so 262K ~6 GiB. Verify.)

Plain verdict: **on 2x B50 at native 262K f16 KV, all-resident is impossible at any usable quant**; even IQ1_M overflows by ~8 GiB. 50 tok/s there depends on engine work hitting ~75% of floor — possible, not likely; plan for ~40.
- **2x B60 24 GB (48 GiB)**: IQ2_XXS all-resident fits (44.5) -> matches HotRod's 55-72 tok/s class, but lossy (flag).
- **2x B70 32 GB (64 GiB) or B70 + B60**: current exact quant all-resident (55.7) -> est 55-70 tok/s, **exact**. This is the clean path to 50.
- One B70 + the B50s (48 GiB): ~85-90% resident, LRU hit ~97-99% (RESULT-weights LRU table: 28 GiB = 98.8%) -> est 45-55 exact.

## 5. 27B deep context (6.49 tok/s at 194K, 25q)
- 25p vs 25a at 49K: 45K cold tokens in RAM add 324 - 80 = **244 ms/pass**. 25q at 194K: 38.9K cold -> ~323 ms. So cold attention costs ~5.5-6 ms per 1K cold tokens.
- Floor: 27B f16 KV = 8 GiB / 262,144 = 32 KB/token (25p OOM note). 45K cold = 1.44 GB/pass -> 19-24 ms at 60-75 GB/s. Compute: 5 rows x ~45K x heads x 128 x 4 flop ~ 5 GFLOP, a few ms on 8 P-cores. **Measured is ~10x over floor = implementation/latency bound**, not hardware.
- Likely causes (verify in the 26c profile): cold tile loop not GQA-shared across the q-heads/rows (re-reads K/V per head), weak threading over (kv-head x tile), and cold attention serialised with GPU hot attention instead of overlapped (LSE merge at end).
- Fix: CPU flash-decode kernel with all 5 rows and all q-heads of a KV group per K/V tile read, 8 P-threads over (kv_head, tile), f16->f32 FMA, run concurrently with GPU hot FA, merge by LSE (already exact, max_err 5e-6). Target cold <=35 ms -> ~115 ms/pass -> **~18 tok/s at len 2.17** (2.8x). Acceptance at depth (2.17) is itself a separate loss vs 3.x at 49K.

## 6. Unsure + cheapest measurement
1. Are CPU experts truly serial with GPU per layer? -> re-read the 25k TIMELINE=3 per-layer timestamps (zero GPU time).
2. Split of the 70 ms GPU wait (dense vs attention vs MoE vs idle bubbles) -> one 49K run with unitrace/onetrace per kernel.
3. Real hand-off latency -> arcint M0 ping-pong microbench (<1 min GPU).
4. Flash-Next 262K KV size and the production reserve on GPU0 -> read existing server.log of 25j (KV buffer lines).
5. Why DECODE_FRAC=0.25 tripled ms/pass -> grep 26a server.log for cache swap/evict counts.
6. Acceptance noise -> repeat champion at 256 decode tokens once; use verify ms as the screen metric.
7. 27B cold kernel profile -> 26c timeline per-layer cold vs hot times (already ran; read the log).
8. Quality loss of IQ2_XXS/IQ2_XS experts -> only if hardware purchase is off the table: KL on a 48K prompt vs current file.
