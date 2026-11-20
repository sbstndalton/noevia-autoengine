# Context test: ladder-lfm3-1.7b-q8 at 262144

**Result: FAIL** — needles missed (7 of 10 recalled, 9 needed)

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 262144 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 232468 (target 235929) |
| Needles recalled | 7 of 10 |
| Answer cut off at the token cap | False |
| Time to first visible answer | 109.44 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 2126.6 tok/s |
| Decode at this fill (server timings) | 40.15 tok/s |
| Answer tokens / reasoning characters | 235 / 0 |
| GPU memory used, peak | 5716 MiB |
| GPU memory resident on the card, at that peak | 5716 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 417 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 45.6 GB |
| Load time | 3 s |
| Wall time of the request | 115.3 s |

Needles by depth (fraction of the prompt): 0.05 ok, 0.16 ok, 0.26 ok, 0.33 ok, 0.42 ok, 0.54 MISSED, 0.66 MISSED, 0.77 ok, 0.88 ok, 0.96 MISSED

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/lfm3-1.7b/LFM3-1.7B-Q8_0.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
The question asks for a list of vault codes for projects mentioned in the material, where each line contains "the vault code for Project X is NNNNNN".

Let me search through the text for these patterns:

- Project GoldenGranary: 888598
- Project NorthernWorkshop: 123646
- Project RuggedCompass: 495185
- Project BrightOrchard: 098418
- Project RuggedRiver: 936710
- Project AmberCompass: 279267
- Project SilverGranary: 991188
- Project HiddenMountain: 032075

Let me list them as a JSON object mapping project name to its code:

{
    "GoldenGranary": "888598",
    "NorthernWorkshop": "123646",
  
```
