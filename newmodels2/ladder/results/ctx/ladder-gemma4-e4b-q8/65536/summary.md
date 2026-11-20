# Context test: ladder-gemma4-e4b-q8 at 65536

**Result: PASS**

| | |
|---|---|
| Native maximum context (GGUF metadata) | 131072 |
| Context asked for | 65536 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 58203 (target 58982) |
| Needles recalled | 10 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 22.40 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 2611.4 tok/s |
| Decode at this fill (server timings) | 24.54 tok/s |
| Answer tokens / reasoning characters | 164 / 0 |
| GPU memory used, peak | 7218 MiB |
| GPU memory resident on the card, at that peak | 7218 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 540 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 45.4 GB |
| Load time | 3 s |
| Wall time of the request | 29.0 s |

Needles by depth (fraction of the prompt): 0.04 ok, 0.14 ok, 0.23 ok, 0.32 ok, 0.44 ok, 0.53 ok, 0.66 ok, 0.76 ok, 0.87 ok, 0.96 ok

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/gemma4-e4b/gemma-4-E4B-it-UD-Q8_K_XL.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
```json
{
  "Project GoldenGranary": 888598,
  "Project NorthernWorkshop": 123646,
  "Project RuggedCompass": 495185,
  "Project BrightOrchard": 098418,
  "Project RuggedRiver": 936710,
  "Project HiddenMountain": 032075,
  "Project AmberCompass": 279267,
  "Project AmberRiver": 681098,
  "Project BrightKettle": 636944,
  "Project SilverGranary": 991188
}
```
```
