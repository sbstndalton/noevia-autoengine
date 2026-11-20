# Context test: ladder-gemma4-31b-qatud-q4-2gpu-tensor at 131072

**Result: FAIL** — did not load (the server did not become healthy; see server-ram.log)

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 131072 (no context extension flags) |
| Loaded | no |
| KV cache | in system RAM (--no-kv-offload), f16 |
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

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/gemma4-31b/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf reasoning=off extra=[-b 2048 --fit on --threads 8 --threads-batch 16 -ctk f16 -ctv f16 --spec-type draft-mtp --spec-draft-n-max 2 --model-draft /m/candidates/hf-downloads/gemma4-31b-mtp/mtp-gemma-4-31B-it.gguf]
