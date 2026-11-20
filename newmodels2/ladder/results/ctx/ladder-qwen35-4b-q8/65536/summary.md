# Context test: ladder-qwen35-4b-q8 at 65536

**Result: PASS**

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 65536 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 58586 (target 58982) |
| Needles recalled | 10 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 34.64 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 1695.7 tok/s |
| Decode at this fill (server timings) | 22.96 tok/s |
| Answer tokens / reasoning characters | 168 / 0 |
| GPU memory used, peak | 8280 MiB |
| GPU memory resident on the card, at that peak | 8280 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 561 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 45.9 GB |
| Load time | 6 s |
| Wall time of the request | 41.9 s |

Needles by depth (fraction of the prompt): 0.04 ok, 0.15 ok, 0.24 ok, 0.33 ok, 0.45 ok, 0.55 ok, 0.67 ok, 0.77 ok, 0.88 ok, 0.96 ok

Server: img=autoengine-llama:5f60181-master gguf=models/Qwen3.5-4B-UD-Q8_K_XL/Qwen3.5-4B-UD-Q8_K_XL.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
```json
{
  "Project GoldenGranary": 888598,
  "Project NorthernWorkshop": 123646,
  "Project RuggedCompass": 495185,
  "Project RuggedRiver": 936710,
  "Project BrightOrchard": 098418,
  "Project BrightKettle": 636944,
  "Project SilverGranary": 991188,
  "Project HiddenMountain": 032075,
  "Project AmberCompass": 279267,
  "Project AmberRiver": 681098
}
```
```
