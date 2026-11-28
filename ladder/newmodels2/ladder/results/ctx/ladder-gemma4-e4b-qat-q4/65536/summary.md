# Context test: ladder-gemma4-e4b-qat-q4 at 65536

**Result: PASS**

| | |
|---|---|
| Native maximum context (GGUF metadata) | 131072 |
| Context asked for | 65536 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 58203 (target 58982) |
| Needles recalled | 10 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 23.12 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 2530.1 tok/s |
| Decode at this fill (server timings) | 35.89 tok/s |
| Answer tokens / reasoning characters | 180 / 0 |
| GPU memory used, peak | 4274 MiB |
| GPU memory resident on the card, at that peak | 4274 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 504 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 45.5 GB |
| Load time | 4 s |
| Wall time of the request | 28.1 s |

Needles by depth (fraction of the prompt): 0.04 ok, 0.14 ok, 0.23 ok, 0.32 ok, 0.44 ok, 0.53 ok, 0.66 ok, 0.76 ok, 0.87 ok, 0.96 ok

Server: img=autoengine-llama:5f60181-master gguf=models/gemma-4-E4B-it-qat-UD-Q4_K_XL/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
```json
{
  "Project GoldenGranary": 888598,
  "Project NorthernWorkshop": 123646,
  "Project RuggedCompass": 495185,
  "Project BrightOrchard": 098418,
  "Project RuggedRiver": 936710,
  "Project BrightKettle": 636944,
  "Project SilverGranary": 991188,
  "Project AmberCompass": 279267,
  "Project AmberRiver": 681098,
  "Project HiddenMountain": 032075,
  "Project BrightOrchard": 098418
}
```
```
