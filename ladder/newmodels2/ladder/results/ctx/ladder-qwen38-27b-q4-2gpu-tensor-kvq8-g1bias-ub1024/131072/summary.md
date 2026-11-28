# Context test: ladder-qwen38-27b-q4-2gpu-tensor-kvq8-g1bias-ub1024 at 131072

**Result: PASS**

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 131072 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, q8_0 |
| Retry | none |
| Prompt tokens actually sent | 116878 (target 117964) |
| Needles recalled | 10 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 359.14 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 325.6 tok/s |
| Decode at this fill (server timings) | 21.39 tok/s |
| Answer tokens / reasoning characters | 161 / 0 |
| GPU memory used, peak | 25615 MiB |
| GPU memory resident on the card, at that peak | 25615 MiB |
| GPU driver memory held in system RAM, peak | 378 MiB |
| Server process memory in system RAM, peak | 1805 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 44.8 GB |
| Load time | 13 s |
| Wall time of the request | 366.6 s |

Needles by depth (fraction of the prompt): 0.05 ok, 0.15 ok, 0.27 ok, 0.39 ok, 0.49 ok, 0.57 ok, 0.64 ok, 0.75 ok, 0.83 ok, 0.92 ok

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf reasoning=off extra=[-b 1024 -ub 1024 -lv 4 --fit on --threads 8 --threads-batch 16 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2]

Answer (first 600 characters):

```
```json
{
  "GoldenGranary": "888598",
  "NorthernWorkshop": "123646",
  "RuggedCompass": "495185",
  "BrightOrchard": "098418",
  "RuggedRiver": "936710",
  "BrightKettle": "636944",
  "AmberCompass": "279267",
  "SilverGranary": "991188",
  "HiddenMountain": "032075",
  "AmberRiver": "681098"
}
```
```
