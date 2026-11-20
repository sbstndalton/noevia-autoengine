# Context test: ladder-qwen35-9b-q4 at 131072

**Result: PASS**

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 131072 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 116878 (target 117964) |
| Needles recalled | 10 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 122.76 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 953.2 tok/s |
| Decode at this fill (server timings) | 19.47 tok/s |
| Answer tokens / reasoning characters | 163 / 0 |
| GPU memory used, peak | 10097 MiB |
| GPU memory resident on the card, at that peak | 10097 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 632 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 41.5 GB |
| Load time | 3 s |
| Wall time of the request | 131.1 s |

Needles by depth (fraction of the prompt): 0.05 ok, 0.15 ok, 0.27 ok, 0.39 ok, 0.49 ok, 0.57 ok, 0.64 ok, 0.75 ok, 0.83 ok, 0.92 ok

Server: img=autoengine-llama:5f60181-master gguf=models/Qwen3.5-9B-UD-Q4_K_XL/Qwen3.5-9B-UD-Q4_K_XL.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
{
  "Project GoldenGranary": 888598,
  "Project NorthernWorkshop": 123646,
  "Project RuggedCompass": 495185,
  "Project BrightOrchard": 098418,
  "Project RuggedRiver": 936710,
  "Project BrightKettle": 636944,
  "Project AmberCompass": 279267,
  "Project HiddenMountain": 032075,
  "Project AmberRiver": 681098,
  "Project SilverGranary": 991188
}
```
