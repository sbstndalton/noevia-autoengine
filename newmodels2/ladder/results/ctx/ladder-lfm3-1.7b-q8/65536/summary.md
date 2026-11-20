# Context test: ladder-lfm3-1.7b-q8 at 65536

**Result: PASS**

| | |
|---|---|
| Native maximum context (GGUF metadata) | 262144 |
| Context asked for | 65536 (no context extension flags) |
| Loaded | yes |
| KV cache | on the GPU, f16 |
| Retry | none |
| Prompt tokens actually sent | 58275 (target 58982) |
| Needles recalled | 10 of 10 |
| Answer cut off at the token cap | True |
| Time to first visible answer | 14.57 s |
| Time to first reasoning token | not measured |
| Prompt processing (server timings) | 4008.8 tok/s |
| Decode at this fill (server timings) | 68.82 tok/s |
| Answer tokens / reasoning characters | 1536 / 0 |
| GPU memory used, peak | 3028 MiB |
| GPU memory resident on the card, at that peak | 3028 MiB |
| GPU driver memory held in system RAM, peak | 184 MiB |
| Server process memory in system RAM, peak | 381 MiB |
| Spilled to system RAM | no |
| Lowest free system memory during the run | 45.6 GB |
| Load time | 3 s |
| Wall time of the request | 36.9 s |

Needles by depth (fraction of the prompt): 0.04 ok, 0.15 ok, 0.24 ok, 0.33 ok, 0.45 ok, 0.55 ok, 0.67 ok, 0.77 ok, 0.88 ok, 0.97 ok

Server: img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/lfm3-1.7b/LFM3-1.7B-Q8_0.gguf reasoning=off extra=[-b 2048 -ctk f16 -ctv f16]

Answer (first 600 characters):

```
We need to find all occurrences of "Project [Name]: the vault code for Project [Name] is NNNNNN." and extract the project name and its corresponding vault code.

Let's scan through the text:

- Project GoldenGranary: 888598
- Project NorthernWorkshop: 123646
- Project RuggedCompass: 495185
- Project BrightOrchard: 098418
- Project AmberCompass: 279267
- Project SilverGranary: 991188
- Project AmberRiver: 681098

Also, there are mentions of other projects like:
- Project RuggedRiver: 936710
- Project HiddenMountain: 032075
- etc.

But we need to list only those explicitly mentioned with "Projec
```
