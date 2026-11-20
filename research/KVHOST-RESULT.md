# Qwen3.8-27B with tensor-split weights and CPU KV

Checkpoint on 2026-11-20, 23:38 UTC. Candidate I completed the uncached 49,152-token request with four target KV layers in RAM and depth-two MTP. The first 36 of 64 greedy token IDs match stock. The native 262,144 context has loaded with ten target layers in RAM and q8_0 target and draft caches. At context 131,072, I recalled all ten needles from 116,878 uncached tokens at 63.71 prefill and 10.16 decode tok/s, with q8_0 target and draft caches and MTP depth two. J/eight-host-layer 241,664 capacity smoke is next.

| Configuration | Allocated context | Filled prompt | Needle recall | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| Stock, target q8_0 KV on both GPUs | 57,344 | 49,152 | Parity control | 355.87 | 20.96 |
| I, four target host layers, target q8_0 | 57,344 | 49,152 | Greedy parity differs at output token 37 | 142.20 | 12.14 |
| Stock, target q8_0 KV on both GPUs | 131,072 | 116,878 | 10/10 | 285.31 | 21.42 |
| I, four target host layers, target and draft q8_0 | 131,072 | 116,878 | 10/10 | 63.71 | 10.16 |
| J, eight target host layers, target and draft q8_0 | 241,664 | 49,152 | Throughput screen | 70.28 | 8.89 |
| Stock, target q8_0 KV on both GPUs | 241,664 | — | — | — | — |
| G, four target host layers, target and draft q8_0 | 131,072 | 116,878 requested | Request failed | — | — |
| G, four target host layers, target and draft q8_0, UB256 | 262,144 | Load only | GPU1 scratch allocation failed | — | — |
| G, ten target host layers, target and draft q8_0, UB128 and draft UB64 | 262,144 | Load only | Healthy at 9,659 MiB on GPU0 | — | — |

The first fix prevented a sharded GPU multiply from overwriting a mirrored input. F kept the Qwen attention gate on the tensor backend after CPU attention and got target warmup through. G kept the built-in MTP cache on the GPUs after its separate CPU-placement path hit a split assertion. The host path uses tiled CPU prefill and grouped CPU decode. The N5 simulated split graph passes at 1, 3 and 64 query rows. See `FIXLOG.md`.

The 49,152-token G parity request and 131,072-context needle request both lost their connection during prefill. The kernel reported copy-engine page faults and the 48K container exited 139. The native UB256 smoke could allocate 2,176 MiB of target KV in RAM, then had 1,031 MiB of GPU1 free against a 1,208 MiB scratch request. The stock 241,664 run also ran out of GPU1 memory and its all-RAM retry aborted during graph allocation.


Native load evidence is `1000-kvhost-14e`. Kernel-based SYCL padding cleared the earlier weight-loading stall in the Level Zero event wait. After GPU1 scratch allocation failures and an over-budget seven-layer balanced split, the original 8150:14255 split with ten host layers fit the GPU0 guard. Startup allocated 5,440 MiB of target KV in RAM, 8,704 MiB total target KV, and 544 MiB of GPU draft KV. The server reported 66/66 layers offloaded and the standard 682 MiB CPU-mapped input weights. The capacity run generated no tokens.

With four target host layers, the first 512-row microbatch and its MTP hidden-state read now trace through completion. The next microbatch reaches graph allocation and then crashes. Disabling chunked exchange and async memory ops or synchronizing each split did not resolve the failure. The local mock verified identical single uncached 49,152-token requests and 64-token parity capture end to end. The tensor trace stops at allocation of `attn_gated-15` in the second microbatch. H (`30d57c3e`) passed N5, then reproduced the live request failure after a successful server smoke. The narrower gate trace locates it in split-state resolution before shard construction. A synthetic N5 A/B reproduced G's stack overflow on graph two at 8 MiB, while the same G test passed with 64 MiB. I clears the cache at buffer reset and passes with 8 MiB. Runtime fix `2fbe3b5e`, tracked regression `bd8162a9`.

The stock and I parity runs used the same prompt token IDs, target q8_0, default f16 draft caches, UB512 and 8 decode threads. Both returned 64 tokens with MTP enabled. Stock accepted 37 of 51 draft tokens, I accepted 37 of 52. I's first differing token was 27718 (stock 321). This one comparison does not identify whether CPU/GPU arithmetic, stock run-to-run drift or MTP caused the divergence. Prefill throughput dropped 60% and decode throughput dropped 42%. Candidate GPU0 usage ended at 7,482 MiB. Evidence: job 20b and `parity-vs-stock.txt`.

## Next action

Wait for running evalq job 1000-kvhost-23b-j-h8-241-recall. It completed the uncached 49,152-token/64-output screen at 70.2782 prefill / 8.8866 decode tok/s, 37/52 accepted draft tokens. It then began the separate uncached full-depth needle prompt (214,559 tokens before chat-template additions) at 23:36Z. Target and draft KV are q8_0; depth-two MTP is enabled. Eight target host layers allocate 4,012 MiB CPU KV, all 66/66 model layers are GPU-offloaded. Smoke GPU0 was 9,762 MiB; measurement heartbeat is 9,849 MiB, under 10,240. Do not kill or resubmit the running job.

Job 21b completed at 23:00Z with all ten needles, 161 answer tokens, no cached prompt tokens and 43.8 GB minimum free host RAM. Native 262,144 remains load-only evidence. Nine/ten-host fallback arms stay staged. The unshipped VNNI trial is preserved as vnni-trial.patch after its 1.7464e-5 numerical-gate failure.
