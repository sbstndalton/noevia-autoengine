# Context test: ladder-gemma4-e2b-q8 at 32768

**Result: FAIL** — needles missed (4 of 10 recalled, 9 needed)

| | |
|---|---|
| Native maximum context (GGUF metadata) | 131072 |
| Context asked for | 32768 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 29370 (target 29491) |
| Needles recalled | 4 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 5.70 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 5206.1 tok/s |
| Decode at this fill (server timings) | 46.29 tok/s |
| Answer tokens / reasoning characters | 72 / 0 |
| GPU memory used, peak | 3341 MiB |
| GPU memory resident on the card, at that peak | 3341 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 462 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 45.5 GB |
| Load time | 4 s |
| Wall time of the request | 7.2 s |

Needles by depth (fraction of the prompt): 0.03 ok, 0.13 ok, 0.24 ok, 0.35 ok, 0.43 MISSED, 0.52 MISSED, 0.61 MISSED, 0.71 MISSED, 0.82 MISSED, 0.95 MISSED

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/gemma4-e2b/gemma-4-E2B-it-UD-Q8_K_XL.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
```json
{
  "Project GoldenGranary": "888598",
  "Project NorthernWorkshop": "123646",
  "Project RuggedCompass": "495185",
  "Project BrightOrchard": "098418"
}
```
```
