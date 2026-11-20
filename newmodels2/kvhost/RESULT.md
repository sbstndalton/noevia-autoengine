# Qwen3.8-27B with tensor-split weights and CPU KV

Checkpoint on 2026-11-20, 22:14 UTC. Candidate G (`4816ce65`, pushed on `kvhost-split`) loaded the native 262,144 context with ten target layers in RAM and depth-two MTP. Mixed-placement recall, speed and token parity still require a successful long request.

| Configuration | Allocated context | Filled prompt | Needle recall | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| Stock, target q8_0 KV on both GPUs | 57,344 | 49,152 | Parity control | 355.87 | 20.96 |
| Stock, target q8_0 KV on both GPUs | 131,072 | 116,878 | 10/10 | 285.31 | 21.42 |
| Stock, target q8_0 KV on both GPUs | 241,664 | — | — | — | — |
| G, four target host layers, target and draft q8_0 | 131,072 | 116,878 requested | Request failed | — | — |
| G, four target host layers, target and draft q8_0, UB256 | 262,144 | Load only | GPU1 scratch allocation failed | — | — |
| G, ten target host layers, target and draft q8_0, UB128 and draft UB64 | 262,144 | Load only | Healthy at 9,659 MiB on GPU0 | — | — |

The first fix prevented a sharded GPU multiply from overwriting a mirrored input. F kept the Qwen attention gate on the tensor backend after CPU attention and got target warmup through. G kept the built-in MTP cache on the GPUs after its separate CPU-placement path hit a split assertion. The host path uses tiled CPU prefill and grouped CPU decode. The N5 simulated split graph passes at 1, 3 and 64 query rows. See `FIXLOG.md`.

The 49,152-token G parity request and 131,072-context needle request both lost their connection during prefill. The kernel reported copy-engine page faults and the 48K container exited 139. The native UB256 smoke could allocate 2,176 MiB of target KV in RAM, then had 1,031 MiB of GPU1 free against a 1,208 MiB scratch request. The stock 241,664 run also ran out of GPU1 memory and its all-RAM retry aborted during graph allocation.


Native load evidence is `1000-kvhost-14e`. Kernel-based SYCL padding cleared the earlier weight-loading stall in the Level Zero event wait. After GPU1 scratch allocation failures and an over-budget seven-layer balanced split, the original 8150:14255 split with ten host layers fit the GPU0 guard. Startup allocated 5,440 MiB of target KV in RAM, 8,704 MiB total target KV, and 544 MiB of GPU draft KV. The server reported 66/66 layers offloaded and the standard 682 MiB CPU-mapped input weights. The capacity run generated no tokens.

With four target host layers, the first 512-row microbatch and its MTP hidden-state read now trace through completion. The next microbatch reaches graph allocation and then crashes. Disabling chunked exchange and async memory ops or synchronizing each split did not resolve the failure. The local mock verified identical single uncached 49,152-token requests and 64-token parity capture end to end. The tensor trace stops at allocation of `attn_gated-15` in the second microbatch. H (`30d57c3e`) passed N5, then reproduced the live request failure after a successful server smoke. The narrower gate trace locates it in split-state resolution before shard construction. A synthetic N5 A/B reproduced G's stack overflow on graph two at 8 MiB, while the same G test passed with 64 MiB. I clears the cache at buffer reset and passes with 8 MiB. Runtime fix `2fbe3b5e`, tracked regression `bd8162a9`.

## Next action

Wait for I (`1000-kvhost-20a/b`) and compare its single uncached 49,152-token result against the stock capture. After a successful request, run recall and throughput at 131,072, then 241,664. Use the 262,144 smoke as capacity evidence and exclude the over-budget balanced split.
