# Context test: ladder-sensenova-loop-9b-q4-2gpu at 131072

**Result: PASS**

| | |
|---|---|
| Native maximum context (GGUF metadata) | 524288 |
| Context asked for | 131072 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 116878 (target 117964) |
| Needles recalled | 10 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 307.00 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 380.9 tok/s |
| Decode at this fill (server timings) | 8.33 tok/s |
| Answer tokens / reasoning characters | 153 / 0 |
| GPU memory used, peak | 13874 MiB |
| GPU memory resident on the card, at that peak | 13874 MiB |
| GPU driver memory held in system RAM, peak | 246 MiB |
| Server process memory in system RAM, peak | 779 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 31.3 GB |
| Load time | 7 s |
| Wall time of the request | 325.3 s |

Needles by depth (fraction of the prompt): 0.05 ok, 0.15 ok, 0.27 ok, 0.39 ok, 0.49 ok, 0.57 ok, 0.64 ok, 0.75 ok, 0.83 ok, 0.92 ok

Server: img=autoengine-llama:5f60181-sensenova-b gguf=candidates/hf-downloads/ladder-sensenova-loop-9b/SenseNova-Loop-9B-Q4_K_M.gguf reasoning=off extra=[-b 2048 --fit on --threads 8 --threads-batch 16 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
{
  "GoldenGranary": 888598,
  "NorthernWorkshop": 123646,
  "RuggedCompass": 495185,
  "BrightOrchard": 98418,
  "RuggedRiver": 936710,
  "BrightKettle": 636944,
  "AmberCompass": 279267,
  "SilverGranary": 991188,
  "AmberRiver": 681098,
  "HiddenMountain": 32075
}
```
