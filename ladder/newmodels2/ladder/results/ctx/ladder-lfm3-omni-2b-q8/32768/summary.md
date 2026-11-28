# Context test: ladder-lfm3-omni-2b-q8 at 32768

**Result: FAIL** — needles missed (7 of 10 recalled, 9 needed)

| | |
|---|---|
| Native maximum context (GGUF metadata) | 128000 |
| Context asked for | 32768 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 29298 (target 29491) |
| Needles recalled | 7 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 6.64 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 4425.6 tok/s |
| Decode at this fill (server timings) | 79.72 tok/s |
| Answer tokens / reasoning characters | 142 / 0 |
| GPU memory used, peak | 2580 MiB |
| GPU memory resident on the card, at that peak | 2580 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 373 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 45.6 GB |
| Load time | 3 s |
| Wall time of the request | 8.4 s |

Needles by depth (fraction of the prompt): 0.03 ok, 0.13 ok, 0.25 ok, 0.35 ok, 0.42 ok, 0.52 MISSED, 0.60 ok, 0.71 MISSED, 0.84 ok, 0.95 MISSED

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/lfm3-omni-2b/LFM3-Omni-2B-Q8_0.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
[
  {"Project": "Project GoldenGranary", "Vault Code": "888598"},
  {"Project": "Project NorthernWorkshop", "Vault Code": "123646"},
  {"Project": "Project RuggedCompass", "Vault Code": "495185"},
  {"Project": "Project RuggedRiver", "Vault Code": "936710"},
  {"Project": "Project AmberCompass", "Vault Code": "279267"},
  {"Project": "Project BrightOrchard", "Vault Code": "098418"},
  {"Project": "Project HiddenMountain", "Vault Code": "032075"}
]
```
