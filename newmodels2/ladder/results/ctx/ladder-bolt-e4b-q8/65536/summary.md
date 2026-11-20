# Context test: ladder-bolt-e4b-q8 at 65536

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
| Time to first visible answer | 23.07 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 2534.7 tok/s |
| Decode at this fill (server timings) | 26.09 tok/s |
| Answer tokens / reasoning characters | 127 / 0 |
| GPU memory used, peak | 6724 MiB |
| GPU memory resident on the card, at that peak | 6724 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 510 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 45.7 GB |
| Load time | 10 s |
| Wall time of the request | 27.9 s |

Needles by depth (fraction of the prompt): 0.04 ok, 0.14 ok, 0.23 ok, 0.32 ok, 0.44 ok, 0.53 ok, 0.66 ok, 0.76 ok, 0.87 ok, 0.96 ok

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/nemotron-bolt-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q8_K_XL.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
{"GoldenGranary": 888598, "NorthernWorkshop": 123646, "RuggedCompass": 495185, "RuggedRiver": 936710, "BrightOrchard": 098418, "HiddenMountain": 032075, "BrightKettle": 636944, "AmberCompass": 279267, "AmberRiver": 681098, "SilverGranary": 991188}
```
