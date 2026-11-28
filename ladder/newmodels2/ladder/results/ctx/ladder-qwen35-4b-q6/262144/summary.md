# Context test: ladder-qwen35-4b-q6 at 262144

**Result: PASS**

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 262144 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 232782 (target 235929) |
| Needles recalled | 10 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 260.08 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 896.0 tok/s |
| Decode at this fill (server timings) | 15.71 tok/s |
| Answer tokens / reasoning characters | 154 / 0 |
| GPU memory used, peak | 13035 MiB |
| GPU memory resident on the card, at that peak | 13035 MiB |
| GPU driver memory held in system RAM, peak | 231 MiB |
| Server process memory in system RAM, peak | 592 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 40.8 GB |
| Load time | 3 s |
| Wall time of the request | 269.8 s |

Needles by depth (fraction of the prompt): 0.05 ok, 0.16 ok, 0.26 ok, 0.33 ok, 0.43 ok, 0.54 ok, 0.66 ok, 0.77 ok, 0.88 ok, 0.96 ok

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/ladder-qwen35-4b/Qwen3.5-4B-UD-Q6_K_XL.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
{
"Project GoldenGranary": "888598",
"Project NorthernWorkshop": "123646",
"Project RuggedCompass": "495185",
"Project RuggedRiver": "936710",
"Project BrightOrchard": "098418",
"Project BrightKettle": "636944",
"Project AmberCompass": "279267",
"Project SilverGranary": "991188",
"Project HiddenMountain": "032075",
"Project AmberRiver": "681098"
}
```
