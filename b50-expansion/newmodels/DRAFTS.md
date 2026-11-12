# Draft heads / speculative decoding (speed-only, b50-sonnet; owner 18:45Z)

Method: `scripts/draftsweep.sh` runs `speed4k.sh` with draft flags into `runs/<model>/draft-<tag>/`; `draftcmp.py` writes `compare.json` (4K decode t/s, short-prompt decode t/s, acceptance rate from the server log, whether greedy outputs match the no-draft run). At most 3 draft lengths per variant. Quality spot-check = greedy output identity on smoke + 2 short prompts (speculative decoding is lossless in theory; batched-verification numerics can flip a token, so "false" means a late divergence, not wrong output).

## Gemma4-26B-A4B UD-Q4_K_XL (2 GPUs, layer split; no-draft: 37.1 t/s @4K, 40.4 short, pp 1382)

| draft | n | acceptance | decode @4K | short decode | vs no-draft (short) | greedy identical (smoke/s1/s2) |
|---|---|---|---|---|---|---|
| none | - | - | 37.1 | 40.4 | 1.00x | - |
| **MTP head** | 2 | 61% | 37.4 | **48.1** | **+19%** | Y / N / Y |
| MTP head | 6 | 36% | 36.3 | 45.1 | +12% | Y / N / N |
| E2B (separate draft model) | 2 | 72% | 19.7 | 18.8 | -53% | Y / N / N |
| E2B | 4 | 58% | 20.6 | 15.0 | -63% | Y / N / Y |
| E2B | 6 | 48% | 20.5 | 12.2 | -70% | Y / N / N |

Finding: the MTP head at n=2 is the only win (+19% short decode, neutral at 4K); a separate E2B draft model costs more than it saves on this MoE (the draft's own forward on the shared GPUs plus lower pp 874 vs 1382). Use MTP n=2 for short/interactive decode; no draft for long-context decode.

## Qwen3-Coder-Next UD-IQ4_XS (tiered, 2 GPUs + 17 layers of CPU experts; no-draft: 25.9 t/s @4K, 24.7 short, pp 709)

| draft | n/m | decode @4K | short decode | pp4k | greedy identical |
|---|---|---|---|---|---|
| none | - | 25.9 | 24.7 | 710 | - |
| n-gram lookup | m=4 | 28.5 | 28.5 | 818 | Y / Y / Y |
| n-gram lookup | m=8 | 28.7 | 29.1 | 804 | Y / Y / Y |
| n-gram lookup | m=16 | 28.2 | 29.2 | 802 | Y / Y / Y |
| Qwen3-0.6B Q8_0 draft model | 2/4/8 | server failed: draft-context KV alloc (2560 MiB) did not fit SYCL0 | | | |

Finding: n-gram lookup is a free **+10-18%** decode with identical greedy output (no extra model, no VRAM); m is not sensitive. The Qwen3.8 0.6-2B draft the owner asked for does not exist (Qwen3.8 has no small sizes), so Qwen3-0.6B (same vocab) was used; it failed to allocate its KV cache next to the tiered main model. Retry queued as 0042-0142-nm-draft-coder-next-fix (draft on GPU1 with q8_0 KV; draft on CPU).
