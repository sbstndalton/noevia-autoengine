# Context test: ladder-lfm3-omni-2b-q8 at 65536

**Result: FAIL** — needles missed (6 of 10 recalled, 9 needed)

| | |
|---|---|
| Native maximum context (GGUF metadata) | 128000 |
| Context asked for | 65536 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 58275 (target 58982) |
| Needles recalled | 6 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 14.68 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 3980.6 tok/s |
| Decode at this fill (server timings) | 69.98 tok/s |
| Answer tokens / reasoning characters | 123 / 0 |
| GPU memory used, peak | 3028 MiB |
| GPU memory resident on the card, at that peak | 3028 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 376 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 45.9 GB |
| Load time | 3 s |
| Wall time of the request | 16.4 s |

Needles by depth (fraction of the prompt): 0.04 ok, 0.15 ok, 0.24 ok, 0.33 MISSED, 0.45 ok, 0.55 MISSED, 0.67 ok, 0.77 MISSED, 0.88 MISSED, 0.97 ok

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/lfm3-omni-2b/LFM3-Omni-2B-Q8_0.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
[
  {"Project": "Project GoldenGranary", "Vault Code": "888598"},
  {"Project": "Project NorthernWorkshop", "Vault Code": "123646"},
  {"Project": "Project RuggedCompass", "Vault Code": "495185"},
  {"Project": "Project RuggedRiver", "Vault Code": "936710"},
  {"Project": "Project AmberCompass", "Vault Code": "279267"},
  {"Project": "Project AmberRiver", "Vault Code": "681098"}
]
```
