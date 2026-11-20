# Context test: ladder-lfm3-1.7b-q4 at 131072

**Result: PASS**

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 131072 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 116759 (target 117964) |
| Needles recalled | 9 of 10 |
| Answer cut off at the token cap | True |
| Time to first visible answer | 37.26 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 3139.2 tok/s |
| Decode at this fill (server timings) | 66.63 tok/s |
| Answer tokens / reasoning characters | 1536 / 0 |
| GPU memory used, peak | 3291 MiB |
| GPU memory resident on the card, at that peak | 3291 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 427 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 41.3 GB |
| Load time | 4 s |
| Wall time of the request | 60.3 s |

Needles by depth (fraction of the prompt): 0.05 ok, 0.15 ok, 0.27 ok, 0.39 ok, 0.49 ok, 0.57 MISSED, 0.64 ok, 0.75 ok, 0.83 ok, 0.92 ok

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/ladder-lfm3-1.7b/LFM3-1.7B-Q4_K_M.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
{
  "Project NorthernWorkshop": 123646,
  "Project GoldenGranary": 888598,
  "Project BrightOrchard": 098418,
  "Project RuggedCompass": 495185,
  "Project RuggedRiver": 936710,
  "Project AmberCompass": 279267,
  "Project AmberRiver": 681098,
  "Project SilverGranary": 991188,
  "Project HiddenMountain": 032075,
  "Project Yoyodyne, Inc.": not found (but there is mention of "Yoyodyne" in the text)
  
  Wait, let me check again for all projects mentioned:

  From scanning:
  - Project GoldenGranary: 888598
  - Project NorthernWorkshop: 123646
  - Project BrightOrchard: 098418
  - Project Rugge
```
