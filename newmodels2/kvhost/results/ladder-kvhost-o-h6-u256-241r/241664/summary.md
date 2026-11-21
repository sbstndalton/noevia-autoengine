# Context test: ladder-kvhost-o-h6-u256-241r at 241664

**Result: PASS**

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 241664 (no context extension flags) |
| Loaded | yes |
| KV cache | in system RAM (--no-kv-offload), q8_0 |
| Retry | none |
| Prompt tokens actually sent | 214571 (target 217497) |
| Needles recalled | 10 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 2255.06 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 95.2 tok/s |
| Decode at this fill (server timings) | 9.87 tok/s |
| Answer tokens / reasoning characters | 161 / 0 |
| GPU memory used, peak | 26441 MiB |
| GPU memory resident on the card, at that peak | 26441 MiB |
| GPU driver memory held in system RAM, peak | 368 MiB |
| Server process memory in system RAM, peak | 4905 MiB |
| Spilled to system RAM | KV cache in system RAM |
| Lowest free system memory during the run | 43.6 GB |
| Load time | not measured |
| Wall time of the request | 2271.3 s |

Needles by depth (fraction of the prompt): 0.05 ok, 0.16 ok, 0.26 ok, 0.34 ok, 0.42 ok, 0.51 ok, 0.65 ok, 0.75 ok, 0.87 ok, 0.96 ok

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
