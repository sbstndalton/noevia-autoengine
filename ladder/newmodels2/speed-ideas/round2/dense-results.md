### 2. Qwen3.8-27B exactness and speed

The depth-2 target remained much faster, but none of the exactness arms met both 6/6 identity and 23 tok/s at 14K. These jobs used `autoengine-llama:5f60181-master`, tensor split 8150:14255, batch/ubatch 1024/512, 32K allocated context, and greedy native completion with no prompt-cache reuse. Each timing used three cold prompts at each size and 96 generated tokens per prompt. Probability probes were separate 40-token requests on the two round-one disagreement prompts. Jobs 0800-speed2-20a through 28 all finished cleanly. The table compares IDs with the plain run at the same KV precision.

| Target KV / MTP | Prefill tok/s at 4K / 14K | Decode tok/s at 4K / 14K | Accepted / drafted at 4K, 14K | Exact |
|---|---:|---:|---|---:|
| q8_0 plain | 429.37 / 418.09 | 12.74 / 12.11 | — | Reference |
| q8_0 plain, identical repeat | 421.51 / 411.44 | 12.56 / 12.00 | — | 5/6 |
| q8_0 depth 2 | 408.88 / 397.91 | 25.55 / 22.51 | 167/234, 163/242 | 4/6 |
| q8_0 MTP initialized, p-min 1.01 | 407.95 / 396.49 | 11.66 / 11.09 | 0/0, 0/0 | 4/6 |
| q8_0 depth 1 | 408.59 / 396.91 | 21.27 / 19.32 | 132/152, 128/156 | 1/6 |
| f16 plain | 427.14 / 416.82 | 12.53 / 11.49 | — | Reference |
| f16 depth 2 | 406.81 / 397.75 | 25.61 / 22.49 | 171/226, 164/240 | 3/6 |

- Depth 2 was 2.01x faster at 4K and 1.86x at 14K than plain q8_0. The 14K median was 22.51 tok/s in this round, below 23, versus the earlier 23.85 tok/s on the same 96-token suite. Shallowing the draft lowered throughput. f16 did not restore equality or raise 14K throughput.
- The 96-token q8_0 timing mismatches were 4096-3 at token 31 (357 vs 1061) and 14336-3 at token 27 (264 vs 357). In the separate probability probes, both prompts had changed target probabilities at token 1, before verification. At token 11, the plain target's top-two gaps were just 0.01335 and 0.02530 log-probability; MTP switched their ranking (2250/1330 and 12103/43697). In f16, token 11 flipped between 2250/1330 with a plain gap of 0.00711, and token 27 flipped between 264/357 with a plain gap of 0.00973.
- Zero-proposal MTP also changed target log probabilities from token 1 and flipped both token-11 near-ties in the diagnostic suite, with zero draft tokens recorded for all requests. The plain/plain repeat likewise showed log-probability drift from token 1 and flipped token 11 on the 4K timing case. The exact same plain image and config also matched only 4/6 round-one plain sequences at the same 96-token generation length.
- This localizes the observed divergence to a target numerical difference already present at prefill's first sampled output. Draft verification, rejected-draft rollback, and q8_0 KV are each unnecessary for the observed flips. MTP initialization changes the target prefill graph: it enables unmasked `h_nextn` output and two recurrent snapshots, while the plain target crops before the final layer FFN and uses zero snapshots. These differences can change the execution path and accumulation order. The repeat also demonstrates baseline variation with the graph settings held fixed. The probe did not resolve the individual kernel or explain the source of that baseline variation.
- Full native tokens and target top-five probabilities are in `round2/results/ladder-speed2-dense-*/timing-*/`. Reproduce with `round2/diagnose.py` and the round-one comparator extended at `5991c590`. The existing checker mock passed through the N5. The scoped wrapper's rsync reported that some stale nonempty directories in the N5 mirror could not be deleted. No engine build or new image was needed.
