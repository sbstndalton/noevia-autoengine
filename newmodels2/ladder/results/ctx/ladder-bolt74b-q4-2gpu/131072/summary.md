# Context test: ladder-bolt74b-q4-2gpu at 131072

**Result: PASS**

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 131072 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 116739 (target 117964) |
| Needles recalled | 10 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 574.09 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 203.4 tok/s |
| Decode at this fill (server timings) | 14.38 tok/s |
| Answer tokens / reasoning characters | 142 / 0 |
| GPU memory used, peak | 18926 MiB |
| GPU memory resident on the card, at that peak | 18926 MiB |
| GPU driver memory held in system RAM, peak | 449 MiB |
| Server process memory in system RAM, peak | 1011 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 43.7 GB |
| Load time | 31 s |
| Wall time of the request | 583.9 s |

Needles by depth (fraction of the prompt): 0.05 ok, 0.15 ok, 0.27 ok, 0.39 ok, 0.49 ok, 0.57 ok, 0.64 ok, 0.74 ok, 0.83 ok, 0.93 ok

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/nemotron-bolt-74b/UD-Q4_K_XL/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-UD-Q4_K_XL-00001-of-00003.gguf reasoning=off extra=[-b 2048 --fit on --threads 8 --threads-batch 16 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
{"Project GoldenGranary": "888598", "Project NorthernWorkshop": "123646", "Project RuggedCompass": "495185", "Project BrightOrchard": "098418", "Project RuggedRiver": "936710", "Project BrightKettle": "636944", "Project AmberCompass": "279267", "Project SilverGranary": "991188", "Project HiddenMountain": "032075", "Project AmberRiver": "681098"}
```
