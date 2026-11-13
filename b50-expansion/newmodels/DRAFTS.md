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

## (SUPERSEDED, MODEL REMOVED 2026-11-12 23:40Z; history only) Qwen3-Coder-Next UD-IQ4_XS (tiered, 2 GPUs + 17 layers of CPU experts; no-draft: 25.9 t/s @4K, 24.7 short, pp 709)

| draft | n/m | decode @4K | short decode | pp4k | greedy identical |
|---|---|---|---|---|---|
| none | - | 25.9 | 24.7 | 710 | - |
| n-gram lookup | m=4 | 28.5 | 28.5 | 818 | Y / Y / Y |
| n-gram lookup | m=8 | 28.7 | 29.1 | 804 | Y / Y / Y |
| n-gram lookup | m=16 | 28.2 | 29.2 | 802 | Y / Y / Y |
| Qwen3-0.6B Q8_0 draft model | 2/4/8 | server failed: draft-context KV alloc (2560 MiB) did not fit SYCL0 | | | |

Finding: n-gram lookup is a free **+10-18%** decode with identical greedy output (no extra model, no VRAM); m is not sensitive. The Qwen3.8 0.6-2B draft the owner asked for does not exist (Qwen3.8 has no small sizes), so Qwen3-0.6B (same vocab) was used; it failed to allocate its KV cache next to the tiered main model. 
Fix (draft KV in q8_0 `-ctkd/-ctvd`, draft on GPU1 `-devd SYCL1`, or on CPU `-devd none`; n=4) makes it load and run, but it is a net loss:

| draft | n | accept | decode @4K | short decode | pp4k |
|---|---|---|---|---|---|
| Qwen3-0.6B on GPU1 | 4 | 50% | 11.9 | 15.2 | 616 |
| Qwen3-0.6B on CPU | 4 | 50% | 7.9 | 14.0 | 164 |

A 50% acceptance rate on this tiered MoE cannot pay for the draft's sequential forward and the card hop. **Rejected; use n-gram (+10-18%).**

## GLM-4.7-Flash UD-Q4_K_XL (2 GPUs; no-draft: 24.6 t/s @4K, 28.0 short, pp 1396)

No MTP/nextn head in the GGUF, and no small same-vocab draft model exists, so only n-gram lookup was tried:

| draft | m | decode @4K | short decode | greedy identical |
|---|---|---|---|---|
| none | - | 24.6 | 28.0 | - |
| n-gram | 4 / 8 / 16 | 24.5 / 24.5 / 24.4 | 28.0 / 28.0 / 28.0 | Y (all) |

Finding: **no gain** (±0.5%, no loss either). The sweep prompts have little verbatim repetition; n-gram only pays on repetitive code/edit-style output (as on Coder-Next, +10-18%). Leave it off for GLM-4.7 chat; harmless to enable for coding.

## Nemotron Bolt-74B / Bolt-E4B
Bolt-74B: hybrid-Mamba MoE with no draft head, not run (n-gram on recurrent-state models cannot roll back cheaply). Bolt-E4B (Gemma-4 E4B arch) was measured earlier with the Gemma E4B MTP head (see REPORT.md speed notes).

## Before/after the combined engine build (2026-11-12 23:13Z, job 0042-0144; same flags, image is the only difference)
`llama-sycl:459ab1cd-combo-b50` (before) vs `autoengine-llama:b303b74-b50` (after). Speed-only; swap check OK on all runs.

| model (flags) | decode @4K before -> after | short decode before -> after | pp4k before -> after | greedy identical (smoke/s1/s2), before = after |
|---|---|---|---|---|
| Gemma4-26B-A4B (MTP n=2; accept 61% -> 64%) | 38.0 -> 37.8 | 48.3 -> 48.2 | 1356 -> 1368 | Y/N/Y both |
| Qwen3-Coder-Next (n-gram m=8) | 28.6 -> 28.4 | 28.3 -> 29.2 | 813 -> 809 | Y/Y/Y both |
| GLM-4.7-Flash (no draft) | 24.6 -> 24.5 | 28.1 -> 28.2 | 1384 -> 1383 | Y/Y/Y both |

Verdict: **no regression, no gain** (all within 1-3%, the run-to-run noise); output is unchanged. The new build's wins are in the switched-off features (trimmed qwen35 MTP head, Q4_0 reordered MoE), which these three models do not use.
