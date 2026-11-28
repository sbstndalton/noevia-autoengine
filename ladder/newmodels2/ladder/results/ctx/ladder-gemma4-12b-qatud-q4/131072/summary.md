# Context test: ladder-gemma4-12b-qatud-q4 at 131072

**Result: FAIL** — needles missed (8 of 10 recalled, 9 needed)

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 131072 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 117767 (target 117964) |
| Needles recalled | 8 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 249.13 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 473.1 tok/s |
| Decode at this fill (server timings) | 13.16 tok/s |
| Answer tokens / reasoning characters | 135 / 0 |
| GPU memory used, peak | 10003 MiB |
| GPU memory resident on the card, at that peak | 10003 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 1125 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 38.6 GB |
| Load time | 3 s |
| Wall time of the request | 259.3 s |

Needles by depth (fraction of the prompt): 0.05 ok, 0.15 MISSED, 0.27 ok, 0.40 ok, 0.50 ok, 0.57 ok, 0.65 ok, 0.75 ok, 0.84 ok, 0.93 MISSED

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/ladder-gemma4-12b-qatud/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
```json
{
  "Project GoldenGranary": "888598",
  "Project RuggedCompass": "495185",
  "Project AmberCompass": "279267",
  "Project SilverGranary": "991188",
  "Project HiddenMountain": "032075",
  "Project BrightOrchard": "098418",
  "Project BrightKettle": "636944",
  "Project RuggedRiver": "936710"
}
```
```
