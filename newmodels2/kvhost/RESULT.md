# Qwen3.8-27B with tensor-split weights and CPU KV

Checkpoint as of 2026-11-20 17:05Z. Candidate E is built and queued. No mixed-placement context result has been measured yet.

| Configuration | Allocated context | Filled prompt | Needle recall | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| Stock, target q8_0 KV on both GPUs | 131072 | 116878 | 10/10 | 285.31 | 21.42 |
| Stock, target q8_0 KV on both GPUs | 241664 | — | — | — | — |

The stock 241664 run ran out of GPU1 memory. Its all-RAM retry aborted during graph allocation. The context allocation and the needle test's filled prompt are different quantities. The ladder normally fills about 90 percent of the context.

Engine branch `kvhost-split` is pushed at `8f88278e`, and the E image is `autoengine-llama:5f60181-kvhost-e`. The host path gathers query heads to CPU attention and returns the result through the local GPU gate with a separate output allocation. E uses tiled CPU prefill and grouped CPU decode over q8_0 KV. The N5 simulated split graph matches bit for bit and the tiled CPU attention differs from the untiled numerical reference by at most 1.67e-6. See `FIXLOG.md` for details and the unsuccessful decode-chunking trial.

The owner requires every model speed or parity prompt to use at least 49152 tokens. The only smaller cases are health-only server-load checks. No new low-length model measurements have been submitted.

## Next action

Wait for evalq jobs `1000-kvhost-00*` through `1000-kvhost-05-48k-e-h4`. Review the original crash diagnostic, then compare the E and control `tokens.json` files with `engine-token-check.py compare`. The comparison holds the 57344 context and the 49152-token input fixed. The 262144 capacity smoke uses four target host layers, UB256, 16 decode threads and q8_0 for the draft cache too. This is server load only. Subsequent context tests use the ladder at 131072 and 241664, with 262144 tested directly if the measured runtime and memory permit. Preserve the 10240 MiB GPU0 cap. At long depth consider lower microbatch sizes and 16 decode threads before changing the tensor weight split. Verify actual target and draft KV types, host buffer sizes, MTP statistics and filled prompt length from their logs.

Start 15:52Z. Controller report due around 20:22Z at the latest if unfinished. Do not stop any running evalq job.
