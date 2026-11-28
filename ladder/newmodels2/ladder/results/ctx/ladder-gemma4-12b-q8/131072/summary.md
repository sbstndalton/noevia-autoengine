# Context test: ladder-gemma4-12b-q8 at 131072

**Result: FAIL** — needles missed (6 of 10 recalled, 9 needed)

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 131072 (no context extension flags) |
| Loaded | yes |
| KV cache | in system RAM (--no-kv-offload), f16 |
| Retry | KV on the GPU did not load (out of GPU memory); retried once with the KV cache in system RAM |
| Prompt tokens actually sent | 117767 (target 117964) |
| Needles recalled | 6 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 261.32 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 451.0 tok/s |
| Decode at this fill (server timings) | 1.76 tok/s |
| Answer tokens / reasoning characters | 103 / 0 |
| GPU memory used, peak | 13984 MiB |
| GPU memory resident on the card, at that peak | 13984 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 3818 MiB |
| Spilled to system RAM | KV cache in system RAM |
| Lowest free system memory during the run | 38.4 GB |
| Load time | 6 s |
| Wall time of the request | 319.1 s |

Needles by depth (fraction of the prompt): 0.05 ok, 0.15 ok, 0.27 ok, 0.40 ok, 0.50 MISSED, 0.57 MISSED, 0.65 ok, 0.75 ok, 0.84 MISSED, 0.93 MISSED

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/ladder-gemma4-12b/gemma-4-12b-it-UD-Q8_K_XL.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
```json
{
  "Project GoldenGranary": "888598",
  "Project RuggedCompass": "495185",
  "Project NorthernWorkshop": "123646",
  "Project AmberCompass": "279267",
  "Project BrightOrchard": "098418",
  "Project SilverGranary": "991188"
}
```
```
