# Context test: ladder-lfm3-omni-2b-q8 at 128000

**Result: FAIL** — cut off (the answer hit the 1536-token cap with 2 of 10 needles given)

| | |
|---|---|
| Native maximum context (GGUF metadata) | 128000 |
| Context asked for | 128000 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 113776 (target 115200) |
| Needles recalled | 2 of 10 |
| Answer cut off at the token cap | True |
| Time to first visible answer | 35.89 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 3176.2 tok/s |
| Decode at this fill (server timings) | 56.79 tok/s |
| Answer tokens / reasoning characters | 1536 / 0 |
| GPU memory used, peak | 3886 MiB |
| GPU memory resident on the card, at that peak | 3886 MiB |
| GPU driver memory held in system RAM, peak | 196 MiB |
| Server process memory in system RAM, peak | 450 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 45.4 GB |
| Load time | 3 s |
| Wall time of the request | 62.9 s |

Needles by depth (fraction of the prompt): 0.05 MISSED, 0.15 MISSED, 0.27 MISSED, 0.40 MISSED, 0.50 MISSED, 0.57 MISSED, 0.65 ok, 0.75 MISSED, 0.84 MISSED, 0.93 ok

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/lfm3-omni-2b/LFM3-Omni-2B-Q8_0.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
[
  {"Project": "Project AmberRiver", "Vault Code": "681098"},
  {"Project": "Project AmberCompass", "Vault Code": "279267"},
  {"Project": "Project AmberGranary", "Vault Code": "888598"},
  {"Project": "Project AmberRiver", "Vault Code": "936710"},
  {"Project": "Project AmberRiver", "Vault Code": "681098"},
  {"Project": "Project AmberRiver", "Vault Code": "936710"},
  {"Project": "Project AmberRiver", "Vault Code": "936710"},
  {"Project": "Project AmberRiver", "Vault Code": "936710"},
  {"Project": "Project AmberRiver", "Vault Code": "936710"},
  {"Project": "Project AmberRiver", "Vault Co
```
