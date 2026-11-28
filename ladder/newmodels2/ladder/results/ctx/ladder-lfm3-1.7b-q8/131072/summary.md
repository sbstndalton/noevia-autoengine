# Context test: ladder-lfm3-1.7b-q8 at 131072

**Result: PASS**

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 131072 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 116759 (target 117964) |
| Needles recalled | 9 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 36.89 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 3170.9 tok/s |
| Decode at this fill (server timings) | 55.93 tok/s |
| Answer tokens / reasoning characters | 384 / 0 |
| GPU memory used, peak | 3925 MiB |
| GPU memory resident on the card, at that peak | 3925 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 427 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 45.8 GB |
| Load time | 3 s |
| Wall time of the request | 43.7 s |

Needles by depth (fraction of the prompt): 0.05 ok, 0.15 ok, 0.27 ok, 0.39 ok, 0.49 MISSED, 0.57 ok, 0.64 ok, 0.75 ok, 0.83 ok, 0.92 ok

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/lfm3-1.7b/LFM3-1.7B-Q8_0.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
{
  "Project NorthernWorkshop": 123646,
  "Project RuggedCompass": 495185,
  "Project AmberCompass": 279267,
  "Project BrightOrchard": 098418,
  "Project SilverGranary": 991188,
  "Project RuggedRiver": 681098,
  "Project HiddenMountain": 032075,
  "Project GoldenGranary": 888598,
  "Project BrightKettle": 636944,
  "Project Project NorthernWorkshop" is not listed, but I see:
  - "Project RuggedCompass: 495185"
  - "Project RuggedRiver: 936710" (found earlier)
  Let me check again for all projects mentioned in the text:

From scanning the document:
- Project GoldenGranary: 888598
- Project No
```
