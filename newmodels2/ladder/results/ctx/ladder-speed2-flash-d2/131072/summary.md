# Context test: ladder-speed2-flash-d2 at 131072

**Result: PASS**

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 131072 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 116878 (target 117964) |
| Needles recalled | 10 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 866.46 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 134.9 tok/s |
| Decode at this fill (server timings) | 14.85 tok/s |
| Answer tokens / reasoning characters | 164 / 0 |
| GPU memory used, peak | 19154 MiB |
| GPU memory resident on the card, at that peak | 19154 MiB |
| GPU driver memory held in system RAM, peak | 1461 MiB |
| Server process memory in system RAM, peak | 1171 MiB |
| Spilled to system RAM | 1461 MiB of GPU driver memory in system RAM |
| Lowest free system memory during the run | 44.9 GB |
| Load time | 25 s |
| Wall time of the request | 877.4 s |

Needles by depth (fraction of the prompt): 0.05 ok, 0.15 ok, 0.27 ok, 0.39 ok, 0.49 ok, 0.57 ok, 0.64 ok, 0.75 ok, 0.83 ok, 0.92 ok

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf reasoning=off extra=[-b 1024 --fit on -t 16 --no-warmup -ctk f16 -ctv f16 -lm mmap --spec-type draft-mtp --spec-draft-n-max 2 --model-draft /m/candidates/hf-downloads/qwen3.8-flash-next/MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf]

Answer (first 600 characters):

```
{
  "Project GoldenGranary": "888598",
  "Project NorthernWorkshop": "123646",
  "Project RuggedCompass": "495185",
  "Project BrightOrchard": "098418",
  "Project RuggedRiver": "936710",
  "Project BrightKettle": "636944",
  "Project AmberCompass": "279267",
  "Project SilverGranary": "991188",
  "Project HiddenMountain": "032075",
  "Project AmberRiver": "681098"
}
```
