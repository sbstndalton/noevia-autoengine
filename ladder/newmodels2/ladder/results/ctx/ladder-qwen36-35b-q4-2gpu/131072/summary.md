# Context test: ladder-qwen36-35b-q4-2gpu at 131072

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
| Time to first visible answer | 177.21 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 660.1 tok/s |
| Decode at this fill (server timings) | 26.61 tok/s |
| Answer tokens / reasoning characters | 164 / 0 |
| GPU memory used, peak | 19550 MiB |
| GPU memory resident on the card, at that peak | 19550 MiB |
| GPU driver memory held in system RAM, peak | 368 MiB |
| Server process memory in system RAM, peak | 856 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 44.3 GB |
| Load time | 10 s |
| Wall time of the request | 183.3 s |

Needles by depth (fraction of the prompt): 0.05 ok, 0.15 ok, 0.27 ok, 0.39 ok, 0.49 ok, 0.57 ok, 0.64 ok, 0.75 ok, 0.83 ok, 0.92 ok

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/ladder-qwen36-mtp/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf reasoning=off extra=[-b 2048 --fit on --threads 8 --threads-batch 16 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
{
  "Project GoldenGranary": "888598",
  "Project NorthernWorkshop": "123646",
  "Project RuggedCompass": "495185",
  "Project BrightOrchard": "098418",
  "Project RuggedRiver": "936710",
  "Project BrightKettle": "636944",
  "Project SilverGranary": "991188",
  "Project HiddenMountain": "032075",
  "Project AmberCompass": "279267",
  "Project AmberRiver": "681098"
}
```
