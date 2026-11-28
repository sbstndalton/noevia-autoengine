# Context test: ladder-gemma4-26b-qatud-q4 at 131072

**Result: PASS**

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 131072 (no context extension flags) |
| Loaded | yes |
| KV cache | in system RAM (--no-kv-offload), f16 |
| Retry | KV on the GPU did not load (out of GPU memory); retried once with the KV cache in system RAM |
| Prompt tokens actually sent | 117767 (target 117964) |
| Needles recalled | 9 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 207.13 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 569.2 tok/s |
| Decode at this fill (server timings) | 1.93 tok/s |
| Answer tokens / reasoning characters | 164 / 0 |
| GPU memory used, peak | 14828 MiB |
| GPU memory resident on the card, at that peak | 14828 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 4076 MiB |
| Spilled to system RAM | KV cache in system RAM |
| Lowest free system memory during the run | 35.0 GB |
| Load time | 6 s |
| Wall time of the request | 291.7 s |

Needles by depth (fraction of the prompt): 0.05 MISSED, 0.15 ok, 0.27 ok, 0.40 ok, 0.50 ok, 0.57 ok, 0.65 ok, 0.75 ok, 0.84 ok, 0.93 ok

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/ladder-gemma4-26b-qatud/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
```json
{
  "Project GoldenGranary": "88598",
  "Project NorthernWorkshop": "123646",
  "Project RuggedCompass": "495185",
  "Project AmberRiver": "681098",
  "Project AmberCompass": "279267",
  "Project BrightOrchard": "098418",
  "Project RuggedRiver": "936710",
  "Project HiddenMountain": "032075",
  "Project SilverGranary": "991188",
  "Project BrightKettle": "636944"
}
```
```
