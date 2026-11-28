# Context test: ladder-flint-q4-2gpu at 131072

**Result: FAIL** — cut off (the answer hit the 8192-token cap with 0 of 10 needles given; no visible answer began)

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 131072 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 115777 (target 117964) |
| Needles recalled | 0 of 10 |
| Answer cut off at the token cap | True |
| Time to first visible answer | not measured |
| Time to first reasoning token | 761.19 s |
| Prompt processing (server timings) | 152.2 tok/s |
| Decode at this fill (server timings) | 24.19 tok/s |
| Answer tokens / reasoning characters | 8192 / 34494 |
| GPU memory used, peak | 19572 MiB |
| GPU memory resident on the card, at that peak | 19572 MiB |
| GPU driver memory held in system RAM, peak | 451 MiB |
| Server process memory in system RAM, peak | 809 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 45.3 GB |
| Load time | 11 s |
| Wall time of the request | 1099.7 s |

Needles by depth (fraction of the prompt): 0.05 MISSED, 0.15 MISSED, 0.27 MISSED, 0.39 MISSED, 0.48 MISSED, 0.56 MISSED, 0.63 MISSED, 0.73 MISSED, 0.82 MISSED, 0.93 MISSED

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/flint/flint-UD-Q4_K_XL.gguf reasoning=on extra=[-b 2048 --fit on --threads 8 --threads-batch 16 -ctk f16 -ctv f16]
