# Context test: ladder-qwen38-27b-q4-2gpu-tensor-kvq8-g1bias at 241664

**Result: FAIL** — did not load (the server did not become healthy; see server-ram.log)

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 241664 (no context extension flags) |
| Loaded | no |
| KV cache | in system RAM (--no-kv-offload), q8_0 |
| Retry | KV on the GPU did not load (out of GPU memory); retried once with the KV cache in system RAM |
| Prompt tokens actually sent | not measured (target not measured) |
| Needles recalled | 0 of 10 |
| Answer cut off at the token cap | not measured |
| Time to first visible answer | not measured |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | not measured |
| Decode at this fill (server timings) | not measured |
| Answer tokens / reasoning characters | not measured / not measured |
| GPU memory used, peak | not measured |
| GPU memory resident on the card, at that peak | not measured |
| GPU driver memory held in system RAM, peak | not measured |
| Server process memory in system RAM, peak | not measured |
| Spilled to system RAM | not measured |
| Lowest free system memory during the run | not measured |
| Load time | not measured |
| Wall time of the request | not measured |

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf reasoning=off extra=[-b 1024 -ub 512 -lv 4 --fit on --threads 8 --threads-batch 16 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2]
