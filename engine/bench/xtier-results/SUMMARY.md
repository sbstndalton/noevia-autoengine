# Expert tiers ABAB: Qwen3.6-35B-A3B Q8_0, 2x B50 + RAM

decode t/s = median of 3 runs (ladder stream-timing, temperature 0); prefill t/s = median over all sizes.

| arm | pass | decode 1K | decode 4K | decode 14K | prefill |
|---|---|---|---|---|---|
| A plain --fit layer split | 1 | 32.89 | 32.49 | 31.37 | 461.35 |
| B hotx static pin, GPU1 | 1 | 32.19 | 32.02 | 30.60 | 256.72 |
| C tiers, main = GPU0 | 1 | 32.32 | 31.33 | 30.07 | 191.33 |
| D tiers, main = GPU1 | 1 | 30.77 | 29.98 | 28.27 | 235.62 |
| O --cpu-moe, flag off (reference) | 1 | 26.52 | 26.31 | 25.64 | 290.47 |

Mean of passes, change vs A:

| arm | decode 1K | decode 4K | decode 14K | prefill |
|---|---|---|---|---|
| A plain --fit layer split | 32.89 | 32.49 | 31.37 | 461.35 |
| B hotx static pin, GPU1 | 32.19 (-2.1%) | 32.02 (-1.5%) | 30.60 (-2.4%) | 256.72 (-44.4%) |
| C tiers, main = GPU0 | 32.32 (-1.7%) | 31.33 (-3.6%) | 30.07 (-4.1%) | 191.33 (-58.5%) |
| D tiers, main = GPU1 | 30.77 (-6.4%) | 29.98 (-7.7%) | 28.27 (-9.9%) | 235.62 (-48.9%) |
| O --cpu-moe, flag off (reference) | 26.52 (-19.4%) | 26.31 (-19.0%) | 25.64 (-18.3%) | 290.47 (-37.0%) |

Same output at temperature 0 (answers identical / compared; first differing character when not):

- a-1 vs o-1: 4/9 identical; first difference at chars [91, 113, 119, 201, 222]
- b-1 vs o-1: 3/9 identical; first difference at chars [66, 91, 113, 178, 201, 227]
- c-1 vs o-1: 2/9 identical; first difference at chars [24, 66, 81, 91, 178, 222, 433]
- d-1 vs o-1: 2/9 identical; first difference at chars [50, 66, 81, 91, 113, 178, 222]
- b-1 vs a-1: 2/9 identical; first difference at chars [66, 119, 135, 178, 222, 227, 477]
- c-1 vs a-1: 1/9 identical; first difference at chars [24, 66, 81, 113, 119, 135, 178, 311]
- d-1 vs a-1: 3/9 identical; first difference at chars [50, 66, 81, 135, 178, 311]
- o-1 vs a-1: 4/9 identical; first difference at chars [91, 113, 119, 201, 222]

Tier / pin lines from the server logs:

- b-1:
    0.19.906.457 W llama_hot_experts: ranking /xt/heat-d-1.tsv: 10029 entries
    0.19.906.481 W llama_hot_experts: SYCL0: budget 13084 MiB (free 14620 of 16304 MiB, this context 1597 MiB, margin 1536 MiB, cap none)
    0.19.906.488 W llama_hot_experts: SYCL1: budget 13019 MiB (free 14597 of 16304 MiB, this context 1749 MiB, margin 1536 MiB, cap none)
    0.19.907.355 W llama_hot_experts: skipped ranking entries: 0 invalid/repeated, 0 of layers not pinnable (experts not in host memory, or no device), 0 over AE_HOT_EXPERTS_K=0, 5948 over budget, 0 of layers below AE_HOT_EXPERTS_MIN_K=1
    0.23.119.839 W llama_hot_experts: SYCL1: 13008.23 MiB of hot experts (plan 13015.56 MiB)
    0.23.119.843 W llama_hot_experts: pinned 4081 experts of 39 layers (89.7% of their ranked routes); these layers run their routed experts as a device pass plus a host pass
- c-1:
    0.19.853.819 W llama_expert_tiers: SYCL0: budget 1791 MiB (free 14620 of 16304 MiB, this context 1597 MiB, margin 1536 MiB, cap none, process total 3900 MiB)
    0.19.853.833 W llama_expert_tiers: SYCL1: budget 13019 MiB (free 14597 of 16304 MiB, this context 1749 MiB, margin 1536 MiB, cap none, process total none)
    0.19.987.832 W llama_expert_tiers: main GPU SYCL0 (fixed by AE_EXPERT_MAIN_GPU)
    0.19.987.839 W llama_expert_tiers: tier 0 on SYCL0: 13 slots per layer (11 resident + 2 spare) x 40 layers, 1658 MiB
    0.19.987.840 W llama_expert_tiers: tier 1 on SYCL1: 102 slots per layer (100 resident + 2 spare) x 40 layers, 13005 MiB
    0.19.987.842 W llama_expert_tiers: 40 tiered layers of 256 experts; rerank every 8 tokens, heat half-life 256 tokens, per rerank at most 512 fills and 32 swaps (hysteresis 0.25); seed none (0 entries); the rest of each layer runs on the CPU
    5.55.750.035 W llama_expert_tiers: report tokens=60423 routes tier0=19.2% tier1=56.0% host=24.8% resident tier0=426 tier1=3970 moves queued=11794 landed=11718 failed=0 in_queue=0 uploaded=37351 MiB in 15.19 s
- d-1:
    0.19.780.791 W llama_expert_tiers: SYCL0: budget 1791 MiB (free 14620 of 16304 MiB, this context 1597 MiB, margin 1536 MiB, cap none, process total 3900 MiB)
    0.19.780.801 W llama_expert_tiers: SYCL1: budget 13019 MiB (free 14597 of 16304 MiB, this context 1749 MiB, margin 1536 MiB, cap none, process total none)
    0.19.917.219 W llama_expert_tiers: main GPU SYCL1 (fixed by AE_EXPERT_MAIN_GPU)
    0.19.917.228 W llama_expert_tiers: tier 0 on SYCL1: 102 slots per layer (100 resident + 2 spare) x 40 layers, 13005 MiB
    0.19.917.229 W llama_expert_tiers: tier 1 on SYCL0: 13 slots per layer (11 resident + 2 spare) x 40 layers, 1658 MiB
    0.19.917.232 W llama_expert_tiers: 40 tiered layers of 256 experts; rerank every 8 tokens, heat half-life 256 tokens, per rerank at most 512 fills and 32 swaps (hysteresis 0.25); seed none (0 entries); the rest of each layer runs on the CPU
    4.52.733.662 W llama_expert_tiers: report tokens=60375 routes tier0=73.5% tier1=3.6% host=22.9% resident tier0=3990 tier1=429 moves queued=11253 landed=11200 failed=0 in_queue=0 uploaded=35700 MiB in 13.69 s
