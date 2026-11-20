# Qwen3.8-27B with tensor-split weights and CPU KV

Checkpoint on 2026-11-20, 20:28 UTC. Candidate G (`4816ce65`, pushed on `kvhost-split`) starts a 57,344-token server with four target layers of q8_0 KV in RAM and depth-two MTP active. Long requests remain under investigation.

| Configuration | Allocated context | Filled prompt | Needle recall | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| Stock, target q8_0 KV on both GPUs | 57,344 | 49,152 | Parity control | 355.87 | 20.96 |
| Stock, target q8_0 KV on both GPUs | 131,072 | 116,878 | 10/10 | 285.31 | 21.42 |
| Stock, target q8_0 KV on both GPUs | 241,664 | — | — | — | — |
| G, four target host layers, target and draft q8_0 | 131,072 | 116,878 requested | Request failed | — | — |
| G, four target host layers, target and draft q8_0, UB256 | 262,144 | Load only | GPU1 scratch allocation failed | — | — |

The first fix prevented a sharded GPU multiply from overwriting a mirrored input. F kept the Qwen attention gate on the tensor backend after CPU attention and got target warmup through. G kept the built-in MTP cache on the GPUs after its separate CPU-placement path hit a split assertion. The host path uses tiled CPU prefill and grouped CPU decode. The N5 simulated split graph passes at 1, 3 and 64 query rows. See `FIXLOG.md`.

The 49,152-token G parity request and 131,072-context needle request both lost their connection during prefill. The kernel reported copy-engine page faults and the 48K container exited 139. The native UB256 smoke could allocate 2,176 MiB of target KV in RAM, then had 1,031 MiB of GPU1 free against a 1,208 MiB scratch request. The stock 241,664 run also ran out of GPU1 memory and its all-RAM retry aborted during graph allocation.

## Next action

Wait for `1000-kvhost-08b` (native UB128 and a modest GPU0 weight increase) and `1000-kvhost-09a/b` (load and a 49,152-token comparison with the chunked exchange disabled and a SIGSEGV stack capture). After a successful request, run the 131,072 and 241,664 context steps with mixed q8_0 placement, then direct native recall if capacity allows. Compare at least two host-layer counts where they fit. All speed and parity prompts use at least 49,152 tokens.
