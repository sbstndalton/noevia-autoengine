# Context test: ladder-gemma4-e4b-q4 at 131072

**Result: PASS**

| | |
|---|---|
| Native maximum context (GGUF metadata) | 131072 |
| Context asked for | 131072 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 117763 (target 117964) |
| Needles recalled | 10 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 57.48 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 2056.1 tok/s |
| Decode at this fill (server timings) | 26.01 tok/s |
| Answer tokens / reasoning characters | 164 / 0 |
| GPU memory used, peak | 6049 MiB |
| GPU memory resident on the card, at that peak | 6049 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 538 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 44.3 GB |
| Load time | 3 s |
| Wall time of the request | 63.7 s |

Needles by depth (fraction of the prompt): 0.05 ok, 0.15 ok, 0.27 ok, 0.40 ok, 0.50 ok, 0.57 ok, 0.65 ok, 0.75 ok, 0.84 ok, 0.93 ok

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/ladder-gemma4-e4b/gemma-4-E4B-it-UD-Q4_K_XL.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
```json
{
    "Project GoldenGranary": 888598,
    "Project NorthernWorkshop": 123646,
    "Project RuggedCompass": 495185,
    "Project RuggedRiver": 936710,
    "Project HiddenMountain": 032075,
    "Project BrightOrchard": 098418,
    "Project BrightKettle": 636944,
    "Project AmberCompass": 279267,
    "Project AmberRiver": 681098,
    "Project SilverGranary": 991188
}
```
```
