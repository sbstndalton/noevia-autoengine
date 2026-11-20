# Context test: ladder-flashnext-iq3xxs-2gpu at 131072

**Result: FAIL** — did not load (the server did not become healthy; see server-gpu.log)

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 131072 (no context extension flags) |
| Loaded | no |
| KV cache | on the GPU, f16 |
| Retry | none |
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

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf reasoning=off extra=[-b 1024 --fit on -t 16 --no-warmup -ctk f16 -ctv f16 -lm mmap --spec-type draft-mtp --spec-draft-n-max 2]
