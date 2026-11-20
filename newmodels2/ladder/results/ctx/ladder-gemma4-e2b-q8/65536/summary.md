# Context test: ladder-gemma4-e2b-q8 at 65536

**Result: FAIL** — needles missed (6 of 10 recalled, 9 needed)

| | |
|---|---|
| Native maximum context (GGUF metadata) | 131072 |
| Context asked for | 65536 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 58203 (target 58982) |
| Needles recalled | 6 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 11.74 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 5003.4 tok/s |
| Decode at this fill (server timings) | 41.54 tok/s |
| Answer tokens / reasoning characters | 102 / 0 |
| GPU memory used, peak | 3597 MiB |
| GPU memory resident on the card, at that peak | 3597 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 487 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 45.9 GB |
| Load time | 6 s |
| Wall time of the request | 14.2 s |

Needles by depth (fraction of the prompt): 0.04 ok, 0.14 ok, 0.23 ok, 0.32 ok, 0.44 MISSED, 0.53 MISSED, 0.66 ok, 0.76 MISSED, 0.87 ok, 0.96 MISSED

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/gemma4-e2b/gemma-4-E2B-it-UD-Q8_K_XL.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
```json
{
  "Project GoldenGranary": "888598",
  "Project NorthernWorkshop": "123646",
  "Project RuggedCompass": "495185",
  "Project BrightOrchard": "098418",
  "Project AmberCompass": "279267",
  "Project HiddenMountain": "032075"
}
```
```
