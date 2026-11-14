# autoengine: report (2026-11-13 ~19:40Z, Phase 1)

All speed numbers below use one yardstick, **ae-speed v1** (YARDSTICK.md): wall clock from first to last streamed token,
draft-head acceptance included, natural prose. "@4K" is the median of 2 probes after a ~3,650-token prompt. Host load
is recorded with every run. Every step is in ITERATIONS.md.

## Phase 1 result (owner targets: Qwen3.8-Flash-Next and Qwen3.8-27B; Phase 2 not started, li52)
| model | config (planner default = measured best) | short t/s | @4K t/s | prefill t/s | stock reference (same yardstick) |
|---|---|---|---|---|---|
| **Qwen3.8-27B V3.1** UD-Q4_K_XL | our build, tensor split over both B50s + built-in MTP n=2 | **22.4** | **21.6** | 414 | stock llama.cpp + MTP: 13.0 / 12.4 / 367 (**1.7x**) |
| **Qwen3.8-Flash-Next** GSQ-RCO IQ3_XXS (76 GB) | our build, MoE experts on CPU (-ts 26,22 --n-cpu-moe 42) + MTP head n=2 (hot-expert GPU pin under re-test, see note) | **18.0** | **19.3*** | 246 | stock + MTP: 17.1 / 13.2 / 184 (cold cache) |

- **Goal 1** (Flash-Next ≥ 10 t/s @4K, head on): met. Quality acceptance passed: reduced P1 mean 75.2 vs the UD file's 76.8.
- **Goal 2** (27B ≥ 1.25x stock, heads on both sides): met at 1.7x. The quality checkpoint holds: reduced P1 mean 74.3 vs 73.6.
- **Goal 3** (one default build): met with `autoengine-llama:deea01d-ring` for both models; the planner picks each model's measured best.

## What was built
- **Control plane** (`ae/`, Python, with the planner also in Rust `rust/ae-plan`, kept in parity by tests; 64 tests):
  - GGUF accounting, roofline ceilings, a placement planner, a crit-style sealed store, a quality gate (G2 top-k logprob agreement + smoke, reduced P1 at milestones);
  - **self-learning rules:** observations, levers, learned compute buffers and tier budgets, and a measured-best override that `learn()` keeps updated from clean ae-speed-v1 runs;
  - an evalq releaser (one queued job, shared counter).
- **One engine tree** (`engine/llama`: llama.cpp combo + ports), built as one image:
  - the InferSSD SSD expert sink + our SYCL VRAM expert tier (ported, ~20k LOC), with Q2_0 support and fixes;
  - MTP verify batches through the sink in union mode (Rust `rust/verify-batch` + wiring);
  - the b50-link upload ring (Rust, opt-in; SSD-tier default, +8 % @4K);
  - tensor split on our build (`SYCL_ENABLE_DEFAULT_CONTEXTS=0` avoids an upstream cross-device-barrier abort);
  - the trimmed MTP head (PR #31037), the Q4_0/IQ3 MoE reorder, and a deepseek2 tensor-split exclusion.
- Router launcher `rust/ae-launch`; quick checker `rust/ae-quick`.

## What we learned (measured)
- **27B:** tensor split is the lever: +20 % over layer split once our build runs it. MTP n=2 beats n=3 (+5 %). 87 % of each step is still the tensor-split allreduce host round trip; b50-link's device-side exchange is the next big lever (est. up to 2.6x).
- **Flash-Next:** *Flash-Next results on the CPU-expert path depend on the OS page cache (the 76 GB file does not fit the 61 GB of RAM): the same config read 14.3 to 19.3 @4K depending on the previous job. 19.3 is a warm-cache run (045d); stock was measured cold. The hot-expert GPU pin's +24 % was withdrawn as a cache effect; interleaved re-tests are running. On the 111 GB UD file, the SSD tier beat CPU experts (13.9 vs 7.5 t/s). On the 76 GB IQ3_XXS, which mostly fits in RAM, CPU experts win (17.4 vs 13.9 short, prefill 195 vs 50). The draft head is only ~parity on the CPU-expert path: each verify row recomputes the CPU experts.
- **Bugs found and fixed:**
  - a 0-token graph in the sink;
  - the decode-token rule (combo's DEFAULT graph type);
  - the 4 KiB role-padding mismatch on IQ formats;
  - an expert page drop after every verify batch (cost ~20 % head-on);
  - a test fake server measured as a real job (port guard);
  - G2 misalignment from coalesced SSE chunks;
  - host-wide swap counted against our container.
- **Did not help:** SYCL graph replay, `-bs` backend sampling, the nextmix prefetch hint, CPU layers for dense models (~2.55 ms per layer, no overlap), the Unsloth fork.
- **Caching:** slot save/restore of a 31K prefix: 67.7 s cold → 1.9 s restore + 0.3 s TTFT. `--cache-ram` repeat TTFT 8.5 → 0.24 s. `--cache-reuse` is unsupported on the hybrid model.

## Open / next
- b50-link device-side 27B exchange (li57), with the peer-access probe first.
- Flash-Next: re-rank hot experts from an IQ3_XXS trace on QA prompts and tune the pin budget; an activation-sparsity probe for the 27B is parked until after the exchange fix (research/ACT-SPARSITY.md).
- Phase 2 (other models / architectures) when the owner says go.
