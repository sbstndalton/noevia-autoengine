# Verify-batch union statistics (step 1 of research/VERIFY-BATCH-PLAN.md)

Answers the plan's key risk: for a 3-row verify batch, is the per-layer expert union U closer to 20 or to 30?

**Answer: U ≈ 22 for 3 rows (mean 21.74, p50 22, p90 27; ntok×k = 30).** The measured consecutive-token
overlap is o = 0.366, well below the plan's guess of 0.5 but above its o < 0.3 abort threshold. A 3-row verify reads
2.17× a single token's experts, not the 2.0× the plan assumed.

## Provenance and method

- Source: the `aec_trace_route` decode trace of profile run 0300
  (`autoengine-cache/state/cache/0300-profile/out/trace/trace.bin`). That run was still writing the file, so the
  numbers come from a snapshot taken 2026-11-13 06:08:42Z: 14,718,310 bytes, sha256 `68fbc9e9…0979e`, 3,422 decode
  tokens in 13 requests, 48 MoE layers, k = 10.
- The trace has per-token, per-layer decode routing (one `0x02` record per token and layer), which is exactly what
  this analysis needs. It records only real (accepted) tokens. Drafts that verify rejects are never traced, and their
  routing may overlap differently; that is not measured here.
- Tokens and requests are segmented the same way as `expert-cache::trace::decode_tokens`. Each request's
  decode tokens are cut into non-overlapping windows of 2, 3 or 4 consecutive tokens, so a window never crosses a
  request boundary, and every layer of every window goes through `verify_batch::plan::plan` with no held state.
- o is |A ∩ B| / k between consecutive tokens' expert sets in the same layer.
- Reproduce with:

  `timeout 1800 ~/bin/devrun cargo run --release --bin union-stats -- <trace.bin>`

## What it means for the speed model

These are read multipliers, i.e. union bytes relative to one token's experts, in the SSD-bound case. They assume the
union members miss at the same rate as single-token routes. In practice members shared between rows are hotter, so
they will hit somewhat more often.

At acceptance a = 0.7:

| rows | tokens per verify (1+a+…) | reads (U/k) | tokens per read, no queue-depth gain | with the plan's assumed 1.4× NVMe queue-depth gain |
|---|---|---|---|---|
| 2 | 1.70 | 1.635 | 1.04 | 1.46 |
| 3 | 2.19 | 2.174 | 1.01 | 1.41 |
| 4 | 2.53 | 2.665 | 0.95 | 1.33 |

- **On SSD bytes alone verify breaks even.** Any speed-up has to come from the higher NVMe queue depth and from paying
  fixed per-token costs once per verify. The 1.4× queue-depth factor is the plan's assumption and has not been
  measured; nvme-bench can measure it.
- **2 rows (draft n = 1) gives the best ratio.** Each extra row adds about 5 experts per layer.
- **Early layers overlap least.** Layer 0 has o = 0.09 and U(3) ≈ 27.6; the mid-to-late layers 31, 39 and 40 have
  o ≈ 0.55 and U(3) ≈ 18.
- **Requests vary.** Per request, U(3)/k ranges from 1.95 to 2.30.
- **The plan's linear estimate k(1+(ntok−1)(1−o)) holds for 2 rows but overestimates 3 and 4.** Rows further apart
  still share some experts (lag-2 overlap is 0.30), so the actual union is smaller than the estimate.
- **About 28% of 3-row union members are used by two or more rows.** These are the members whose VRAM reads cover
  several rows at once.

## union-stats output

trace: snapshot of `0300-profile/out/trace/trace.bin` at 06:08:42Z (14718310 bytes)

- records: 5357 begin (3423 decode), 164256 route, 1894 prefill
- decode tokens: 3422 in 13 request segments (tokens per segment: 31, 31, 255, 383, 383, 212, 383, 383, 383, 383, 255, 255, 85)
- MoE layers per token: {48: 3422}; experts per route (k): {10: 164256}; using k = 10

## Summary (all layers)

overlap o (lag 1, |A n B| / k): mean 0.366, over 163632 consecutive (token, layer) pairs; lag 2: mean 0.300

| ntok | windows | layer samples | ntok x k | mean U | p50 | p90 | min | max | U / k (read multiplier) | plan estimate k(1+(ntok-1)(1-o)) | union members by multiplicity (1..ntok) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1705 | 81840 | 20 | 16.35 | 16 | 20 | 10 | 20 | 1.635 | 16.34 | 77.6% / 22.4% |
| 3 | 1135 | 54480 | 30 | 21.74 | 22 | 27 | 10 | 30 | 2.174 | 22.69 | 71.5% / 19.0% / 9.5% |
| 4 | 847 | 40656 | 40 | 26.65 | 27 | 34 | 10 | 40 | 2.665 | 29.03 | 68.0% / 19.1% / 7.7% / 5.2% |

## Per request segment

| segment | decode tokens | o (lag 1) | mean U ntok=3 | U/k ntok=3 |
|---|---|---|---|---|
| 0 | 31 | 0.387 | 21.32 | 2.132 |
| 1 | 31 | 0.384 | 21.34 | 2.134 |
| 2 | 255 | 0.427 | 20.54 | 2.054 |
| 3 | 383 | 0.333 | 22.10 | 2.210 |
| 4 | 383 | 0.346 | 22.04 | 2.204 |
| 5 | 212 | 0.365 | 22.06 | 2.206 |
| 6 | 383 | 0.339 | 22.34 | 2.234 |
| 7 | 383 | 0.345 | 22.25 | 2.225 |
| 8 | 383 | 0.342 | 22.32 | 2.232 |
| 9 | 383 | 0.312 | 23.02 | 2.302 |
| 10 | 255 | 0.469 | 19.47 | 1.947 |
| 11 | 255 | 0.471 | 19.46 | 1.946 |
| 12 | 85 | 0.344 | 22.41 | 2.241 |

## Per layer

U as mean / p50 / p90 (ntok x k = 20 / 30 / 40).

| layer | o (lag 1) | U ntok=2 | U ntok=3 | U ntok=4 |
|---|---|---|---|---|
| 0 | 0.098 | 19.01 / 20 / 20 | 27.47 / 28 / 30 | 35.36 / 37 / 39 |
| 1 | 0.201 | 17.93 / 18 / 20 | 25.32 / 26 / 29 | 32.23 / 33 / 38 |
| 2 | 0.200 | 17.90 / 18 / 20 | 25.26 / 26 / 29 | 31.96 / 32 / 37 |
| 3 | 0.374 | 16.18 / 16 / 20 | 21.43 / 22 / 26 | 26.00 / 26 / 32 |
| 4 | 0.288 | 17.10 / 18 / 20 | 23.16 / 23 / 28 | 28.68 / 29 / 35 |
| 5 | 0.275 | 17.23 / 17 / 20 | 23.57 / 24 / 28 | 29.38 / 30 / 35 |
| 6 | 0.250 | 17.48 / 18 / 20 | 24.33 / 25 / 28 | 30.70 / 31 / 36 |
| 7 | 0.259 | 17.38 / 18 / 20 | 24.04 / 24 / 28 | 30.16 / 30 / 36 |
| 8 | 0.436 | 15.70 / 16 / 19 | 20.41 / 21 / 25 | 24.67 / 25 / 31 |
| 9 | 0.417 | 15.89 / 16 / 19 | 20.55 / 20 / 25 | 24.71 / 24 / 30 |
| 10 | 0.375 | 16.30 / 16 / 19 | 21.53 / 22 / 26 | 26.35 / 26 / 32 |
| 11 | 0.386 | 16.17 / 16 / 19 | 21.19 / 21 / 25 | 25.68 / 26 / 31 |
| 12 | 0.262 | 17.34 / 18 / 20 | 23.80 / 25 / 28 | 29.72 / 31 / 35 |
| 13 | 0.348 | 16.53 / 17 / 20 | 22.06 / 22 / 27 | 26.96 / 27 / 33 |
| 14 | 0.362 | 16.43 / 17 / 19 | 21.62 / 22 / 26 | 26.33 / 27 / 32 |
| 15 | 0.500 | 15.01 / 15 / 19 | 18.86 / 19 / 24 | 21.95 / 22 / 28 |
| 16 | 0.445 | 15.56 / 15 / 19 | 19.91 / 20 / 25 | 23.67 / 23 / 29 |
| 17 | 0.355 | 16.49 / 16 / 20 | 21.82 / 22 / 27 | 26.74 / 27 / 33 |
| 18 | 0.267 | 17.31 / 18 / 20 | 23.79 / 24 / 28 | 29.83 / 31 / 36 |
| 19 | 0.367 | 16.36 / 16 / 19 | 21.56 / 22 / 26 | 26.27 / 26 / 32 |
| 20 | 0.378 | 16.22 / 16 / 19 | 21.60 / 22 / 26 | 26.31 / 26 / 33 |
| 21 | 0.313 | 16.90 / 17 / 20 | 22.99 / 23 / 28 | 28.73 / 29 / 35 |
| 22 | 0.187 | 18.13 / 19 / 20 | 25.49 / 26 / 29 | 32.38 / 33 / 38 |
| 23 | 0.420 | 15.80 / 16 / 19 | 20.57 / 20 / 26 | 24.72 / 24 / 31 |
| 24 | 0.397 | 16.04 / 16 / 19 | 21.06 / 21 / 26 | 25.64 / 26 / 32 |
| 25 | 0.405 | 15.98 / 16 / 19 | 20.79 / 21 / 25 | 25.15 / 25 / 31 |
| 26 | 0.363 | 16.39 / 16 / 19 | 21.62 / 22 / 26 | 26.52 / 27 / 32 |
| 27 | 0.385 | 16.17 / 16 / 19 | 21.11 / 21 / 25 | 25.62 / 26 / 31 |
| 28 | 0.262 | 17.39 / 18 / 20 | 23.73 / 24 / 28 | 29.67 / 30 / 35 |
| 29 | 0.349 | 16.53 / 17 / 19 | 21.93 / 22 / 26 | 27.01 / 27 / 33 |
| 30 | 0.388 | 16.14 / 16 / 19 | 21.13 / 21 / 26 | 25.79 / 26 / 32 |
| 31 | 0.542 | 14.62 / 14 / 19 | 18.14 / 18 / 23 | 21.09 / 20 / 28 |
| 32 | 0.492 | 15.10 / 15 / 19 | 19.07 / 19 / 24 | 22.46 / 22 / 29 |
| 33 | 0.388 | 16.13 / 16 / 19 | 21.28 / 21 / 26 | 25.90 / 26 / 33 |
| 34 | 0.285 | 17.13 / 18 / 20 | 23.44 / 24 / 28 | 29.30 / 30 / 36 |
| 35 | 0.434 | 15.67 / 16 / 19 | 20.35 / 20 / 25 | 24.60 / 24 / 31 |
| 36 | 0.486 | 15.16 / 15 / 19 | 19.42 / 19 / 25 | 23.36 / 23 / 31 |
| 37 | 0.381 | 16.17 / 16 / 19 | 21.48 / 22 / 27 | 26.40 / 27 / 33 |
| 38 | 0.233 | 17.68 / 18 / 20 | 24.56 / 25 / 29 | 31.01 / 32 / 37 |
| 39 | 0.553 | 14.48 / 14 / 19 | 18.09 / 17 / 24 | 21.32 / 20 / 29 |
| 40 | 0.535 | 14.64 / 14 / 18 | 18.46 / 18 / 24 | 21.83 / 21 / 29 |
| 41 | 0.473 | 15.29 / 15 / 19 | 19.67 / 19 / 25 | 23.59 / 23 / 30 |
| 42 | 0.330 | 16.66 / 17 / 20 | 22.57 / 23 / 28 | 27.85 / 29 / 35 |
| 43 | 0.487 | 15.13 / 15 / 19 | 19.35 / 19 / 24 | 23.16 / 23 / 30 |
| 44 | 0.442 | 15.53 / 16 / 19 | 20.43 / 20 / 25 | 24.70 / 25 / 31 |
| 45 | 0.444 | 15.51 / 15 / 19 | 20.31 / 20 / 25 | 24.47 / 24 / 30 |
| 46 | 0.410 | 15.91 / 16 / 19 | 20.86 / 21 / 26 | 25.43 / 26 / 31 |
| 47 | 0.322 | 16.75 / 17 / 20 | 22.53 / 23 / 27 | 27.71 / 28 / 34 |
