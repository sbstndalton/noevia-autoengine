# oMLX notes (2026-11-17)

Source: https://github.com/jundot/omlx (Apache-2.0). Read: README, omlx.ai landing page, omlx/engine_pool.py. NOT read: the cache source (omlx/cache/paged_cache.py, paged_ssd_cache.py, prefix_cache.py, hybrid_cache.py), scheduler.py, docs/. So the cache internals below are from the README only.

What it is: an inference server for Apple Silicon on MLX (Python, mlx-lm). Its code cannot run on our Intel cards; only the designs transfer.

| Idea | What it does | Do we have it? | Verdict |
|---|---|---|---|
| Two-tier KV cache | Block-based KV cache: hot tier in RAM, cold tier on SSD (safetensors), restored when a later request matches the prefix, also after a restart. Their claim: second-turn first token under 5 s instead of 30 to 90 s on long contexts (marketing, no table). | Partly. Our build has a RAM prompt cache (8192 MiB, 32 checkpoints, on by default) and `--slot-save-path` for SSD, but SSD save and restore is manual per slot, not automatic by prefix. | Most useful idea. Test first: 3-turn chat with cache_prompt true (already ranked #3 in the Flint council). Build later: automatic save of long prefixes to the models SSD and restore by prefix hash. This directly serves the 128K+ context goal, where a cold 100K prompt costs minutes. |
| Prefix sharing, copy-on-write blocks | Requests with the same start share cache blocks. | No. llama.cpp slots do not share KV. | Later. Only matters with several users or agents at once. |
| KV compression (Affine4/8) | Compressed cache formats with Metal decode. | We have q8_0 KV, which cost 8 to 34% decode in earlier sweeps. | Not applicable (Metal kernels). Owner rule stands: move KV before quantising it. |
| Continuous batching | Up to 8 requests at once, 3.4 to 4.1 times total throughput on their machine. | llama.cpp has parallel slots (`-np`); we run `-np 1`. | Later, and only for multi-agent use. It splits context between slots and does not speed up one chat. |
| Model pool | Several models loaded, LRU eviction, pinning, idle TTL, leases that block eviction mid-request, memory check before a load. | Noevia's model-loader and the auto-engine cover this area. | Pass to the Noevia side as a design reference; not B50 work. |
| Thinking budget and reasoning parser | Per-request cap on reasoning. | Our build has `--reasoning-budget`; untested on Flint. | Already planned (Flint council #1). |
| MTP and block-diffusion speculative decoding | Credits MTPLX and dflash-mlx. | We have draft-mtp, and a DFlash file for Qwen3.8-27B on disk (qwen3.8-27b-dflash2, untested). | MTP: see MTPLX-NOTES.md. DFlash: worth one test after the depth tuner works, if our build can load it. |
| Remote prefill helper | A second machine with NVIDIA GPUs does the prompt processing. | No. | Not applicable today. |

Their published speeds are for an M3 Ultra with 512 GB and tell us nothing about our cards.

## Affine4 / Affine8 KV formats (read 2026-11-17: docs/affine4.md, docs/affine8.md, part of omlx/affine4.py)

- LOSSY. Their docs: "Affine4 is lossy." Output can differ from the uncompressed cache.
- Method: rotate each key or value vector, store one float32 scale per token per head plus signed codes of 4 bits (-8..7) or 8 bits (-128..127). Read back as code x scale, then the inverse rotation. Keys and values both, full-attention layers only; the last full-attention layer stays uncompressed by default.
- Size at head dim 256: 132 bytes (Affine4) or 260 (Affine8) against 512 for float16. Their 32.8K-token test on Qwen3.8-27B: KV 2.00 GiB down to 0.52 (Affine4) or 1.02 (Affine8).
- Speed: no gain. Decode about the same or up to 10% slower (28.7 to 25.7 tok/s on one machine).
- Quality evidence: one passkey retrieval test at 13K tokens, 8 of 8. Their docs say this "does not establish general semantic quality". No perplexity or agreement numbers.
- Their kernel reads the packed codes directly inside attention (Metal). Otherwise it unpacks to float first.

Could we rebuild it: yes, the maths is simple and the licence allows it. Our engine already has KV types q8_0 and 4-bit, which are the same idea without the rotation. The hard part is the attention kernel that reads packed data on the GPU: on our SYCL build that is new accelerator-kernel work and its own project. Without that kernel, quantised KV costs speed (our q8_0 KV cost 8 to 34% decode in earlier sweeps).
Verdict: do not build now. It saves memory, not time, and KV is only about 1 GiB at 32K. It becomes worth it only where KV size is what stops a model reaching 128K or its native maximum. The context ladders will show that per model; test the existing q8_0 KV there first (with its own quality check) before writing any new format.
