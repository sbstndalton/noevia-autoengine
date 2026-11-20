# Context test: ladder-bolt-e4b-q4 at 131072

**Result: FAIL** — needles missed (8 of 10 recalled, 9 needed)

| | |
|---|---|
| Native maximum context (GGUF metadata) | 131072 |
| Context asked for | 131072 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 117763 (target 117964) |
| Needles recalled | 8 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 55.97 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 2112.9 tok/s |
| Decode at this fill (server timings) | 25.02 tok/s |
| Answer tokens / reasoning characters | 100 / 0 |
| GPU memory used, peak | 6315 MiB |
| GPU memory resident on the card, at that peak | 6315 MiB |
| GPU driver memory held in system RAM, peak | 575 MiB |
| Server process memory in system RAM, peak | 533 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 44.1 GB |
| Load time | 6 s |
| Wall time of the request | 59.9 s |

Needles by depth (fraction of the prompt): 0.05 MISSED, 0.15 MISSED, 0.27 ok, 0.40 ok, 0.50 ok, 0.57 ok, 0.65 ok, 0.75 ok, 0.84 ok, 0.93 ok

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/ladder-bolt-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
{"BrightOrchard": 98418, "AmberCompass": 279267, "AmberRiver": 681098, "HiddenMountain": 32075, "RuggedCompass": 495185, "RuggedRiver": 936710, "SilverGranary": 991188, "BrightKettle": 636944}
```
