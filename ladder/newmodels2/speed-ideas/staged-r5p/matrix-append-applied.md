
## Dropped arms log (owner rule 2026-11-24: end a test as soon as it shows no gain; one line per dropped arm; screens use EARLY_ABORT=1 via tools/speed5-early-abort.py)
| D1 | r5-o | `-t 24` decode threads (with FLAT work-stealing) | **DROP** | 21c 49K: 15.54 tg vs 17.29 at `-t 16` (E-cores) |
| D2 | XeMaya | Prompt-routed MoE cache warming (`LLAMA_MOE_CACHE_PROMPT_WARM=1`) | **DROP** | 21c 13.79/14.78 tg at t24; 21e t16 188.1 ms/pass vs 180.9, decode hit 70% vs 74% |
| D3 | Strata/arcint | Faster cache adaptation (ADAPT_EVERY 2, SWAPS 8, PIN_FRAC 0.2/0.6) | **DROP (neutral)** | 21e: hit 74->84% but ms/pass 179.9-181.3 vs 180.9; 3-4 GiB extra uploads cancel the CPU savings |
| D4 | arcint | On-device residency lookup (skip host round trip for all-hit layers) | **DROP at this cache size** | 21d/21f: 92-95% of layers have a miss every pass, so almost no layer could skip the host |
| D5 | Oceanus | Adaptive KV streaming from RAM | **SKIP** | CUDA-only; q8_0 KV fits on-card at 262,144 for both models |
