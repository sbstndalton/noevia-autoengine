# Context test: ladder-qwen38-27b-iq3s-2gpu at 131072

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
| Time to first visible answer | 444.37 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 263.1 tok/s |
| Decode at this fill (server timings) | 3.26 tok/s |
| Answer tokens / reasoning characters | 156 / 0 |
| GPU memory used, peak | 19741 MiB |
| GPU memory resident on the card, at that peak | 19741 MiB |
| GPU driver memory held in system RAM, peak | 368 MiB |
| Server process memory in system RAM, peak | 1485 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 42.6 GB |
| Load time | 7 s |
| Wall time of the request | 491.9 s |

Needles by depth (fraction of the prompt): 0.05 ok, 0.15 ok, 0.27 ok, 0.39 ok, 0.49 ok, 0.57 ok, 0.64 ok, 0.75 ok, 0.83 ok, 0.92 ok

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/ladder-qwen38-27b-ista/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf reasoning=off extra=[-b 2048 --fit on --threads 8 --threads-batch 16 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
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
