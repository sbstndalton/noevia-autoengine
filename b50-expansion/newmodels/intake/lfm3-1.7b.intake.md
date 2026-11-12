# intake: lfm3-1.7b

GGUF: `/srv/noevia-models/candidates/hf-downloads/lfm3-1.7b/LFM3-1.7B-Q8_0.gguf`

- card note: generation_config.json: not present in repo
- card note: config.json: not present in repo
## GGUF header (arch `lfm3`)

- `general.name` = LFM3 1.7B
- `general.size_label` = 1.7B
- `lfm3.block_count` = 24
- `lfm3.context_length` = 262144
- `lfm3.rope.freq_base` = 1000000
- `lfm3.rope.freq_base_swa` = 10000
- `lfm3.attention.sliding_window_pattern` = [24 items, first ["false", "false", "false", "false"]]
- `lfm3.attention.sliding_window` = 256
- `general.file_type` = 7
- chat template in GGUF: yes
- MTP/nextn head keys: none

## Sampling

| setting | value | source | confidence |
|---|---|---|---|
| temperature | 0.1 | README, first of [0.1, 1.0] | NEEDS-REVIEW |
| top_p | 0.95 | README only | medium |
| top_k | 50 | README, first of [50.0, 20.0] | NEEDS-REVIEW |
| repeat_penalty | 1.1 | README only | medium |

## Special knobs

- fork/PR note: `> Supported in [llama.cpp](https://github.com/ggml-org/llama.cpp) [b12088](https://github.com/ggml-org/llama.cpp/releases/tag/b12088) and newer ([#31608](https:`

## Existing conf comparison

- MISSING `--repeat-penalty 1.1` (not in conf)
- MISSING `--temp 0.1` (not in conf)
- MISSING `--top-k 50` (not in conf)
- MISSING `--top-p 0.95` (not in conf)

## Proposed EXTRA fragment

```
--repeat-penalty 1.1 --temp 0.1 --top-k 50 --top-p 0.95
```

## NEEDS-REVIEW

- NEEDS-REVIEW: temperature: README lists several values [0.1, 1.0] (modes?); took the first (0.1), no generation_config value
- NEEDS-REVIEW: top_k: README lists several values [50.0, 20.0] (modes?); took the first (50), no generation_config value
- NEEDS-REVIEW: README mentions a llama.cpp fork/PR/build requirement: check the image
