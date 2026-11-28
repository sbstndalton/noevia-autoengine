# Context test: ladder-gemma4-e2b-q8 at 131072

**Result: FAIL** — needles missed (3 of 10 recalled, 9 needed)

| | |
|---|---|
| Native maximum context (GGUF metadata) | 131072 |
| Context asked for | 131072 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 117763 (target 117964) |
| Needles recalled | 3 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 32.15 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 3686.3 tok/s |
| Decode at this fill (server timings) | 33.46 tok/s |
| Answer tokens / reasoning characters | 56 / 0 |
| GPU memory used, peak | 4108 MiB |
| GPU memory resident on the card, at that peak | 4108 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 523 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 45.4 GB |
| Load time | 7 s |
| Wall time of the request | 33.8 s |

Needles by depth (fraction of the prompt): 0.05 ok, 0.15 ok, 0.27 ok, 0.40 MISSED, 0.50 MISSED, 0.57 MISSED, 0.65 MISSED, 0.75 MISSED, 0.84 MISSED, 0.93 MISSED

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/gemma4-e2b/gemma-4-E2B-it-UD-Q8_K_XL.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
```json
{
  "Project GoldenGranary": "888598",
  "Project NorthernWorkshop": "123646",
  "Project RuggedCompass": "495185"
}
```
```
