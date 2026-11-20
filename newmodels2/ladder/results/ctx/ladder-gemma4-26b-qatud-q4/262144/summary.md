# Context test: ladder-gemma4-26b-qatud-q4 at 262144

**Result: FAIL** — needles missed (8 of 10 recalled, 9 needed)

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 262144 (no context extension flags) |
| Loaded | yes |
| KV cache | in system RAM (--no-kv-offload), f16 |
| Retry | KV on the GPU did not load (out of GPU memory); retried once with the KV cache in system RAM |
| Prompt tokens actually sent | 233862 (target 235929) |
| Needles recalled | 8 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 566.68 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 413.0 tok/s |
| Decode at this fill (server timings) | 1.14 tok/s |
| Answer tokens / reasoning characters | 126 / 0 |
| GPU memory used, peak | 15597 MiB |
| GPU memory resident on the card, at that peak | 15597 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 6829 MiB |
| Spilled to system RAM | KV cache in system RAM |
| Lowest free system memory during the run | 33.0 GB |
| Load time | 9 s |
| Wall time of the request | 676.4 s |

Needles by depth (fraction of the prompt): 0.05 ok, 0.16 MISSED, 0.26 ok, 0.33 MISSED, 0.42 ok, 0.53 ok, 0.66 ok, 0.76 ok, 0.87 ok, 0.96 ok

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/ladder-gemma4-26b-qatud/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
```json
{
  "GoldenGranary": "888598",
  "RuggedCompass": "495185",
  "SilverGranary": "991188",
  "AmberCompass": "279267",
  "HiddenMountain": "032075",
  "AmberRiver": "681098",
  "RuggedRiver": "936710",
  "BrightKettle": "636944"
}
```
```
