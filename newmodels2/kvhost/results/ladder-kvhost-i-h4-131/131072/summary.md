# Context test: ladder-kvhost-i-h4-131 at 131072

**Result: PASS**

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 131072 (no context extension flags) |
| Loaded | yes |
| KV cache | in system RAM (--no-kv-offload), q8_0 |
| Retry | none |
| Prompt tokens actually sent | 116878 (target 117964) |
| Needles recalled | 10 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 1834.67 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 63.7 tok/s |
| Decode at this fill (server timings) | 10.16 tok/s |
| Answer tokens / reasoning characters | 161 / 0 |
| GPU memory used, peak | 23698 MiB |
| GPU memory resident on the card, at that peak | 23698 MiB |
| GPU driver memory held in system RAM, peak | 368 MiB |
| Server process memory in system RAM, peak | 2618 MiB |
| Spilled to system RAM | KV cache in system RAM |
| Lowest free system memory during the run | 43.8 GB |
| Load time | not measured |
| Wall time of the request | 1850.4 s |

Needles by depth (fraction of the prompt): 0.05 ok, 0.15 ok, 0.27 ok, 0.39 ok, 0.49 ok, 0.57 ok, 0.64 ok, 0.75 ok, 0.83 ok, 0.92 ok

Server: q8_0 target and draft KV, depth-two MTP; exact launch in config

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
