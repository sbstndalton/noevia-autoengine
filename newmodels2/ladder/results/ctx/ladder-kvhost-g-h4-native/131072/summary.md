# Context test: ladder-kvhost-g-h4-native at 131072

**Result: FAIL** — request failed (no usage record from the server)

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 131072 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, q8_0 |
| Retry | none |
| Prompt tokens actually sent | not measured (target 117964) |
| Needles recalled | 0 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | not measured |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | not measured |
| Decode at this fill (server timings) | not measured |
| Answer tokens / reasoning characters | not measured / 0 |
| GPU memory used, peak | 23352 MiB |
| GPU memory resident on the card, at that peak | 23352 MiB |
| GPU driver memory held in system RAM, peak | 368 MiB |
| Server process memory in system RAM, peak | 1670 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 44.4 GB |
| Load time | 13 s |
| Wall time of the request | 1.3 s |

Needles by depth (fraction of the prompt): 0.05 MISSED, 0.15 MISSED, 0.27 MISSED, 0.39 MISSED, 0.49 MISSED, 0.57 MISSED, 0.64 MISSED, 0.75 MISSED, 0.83 MISSED, 0.92 MISSED

Server: img=autoengine-llama:5f60181-kvhost-g gguf=candidates/hf-downloads/qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf reasoning=off extra=[-b 1024 -ub 256 -lv 4 --fit on --threads 16 --threads-batch 16 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 2]
