# intake: deepseek-v4-flash

GGUF: `/srv/noevia-models/candidates/hf-downloads/deepseek-v4-flash/UD-IQ3_XXS/DeepSeek-V4-Flash-0731-UD-IQ3_XXS-00001-of-00004.gguf`

- card note: generation_config.json: not present in repo
- card note: config.json: not present in repo
## GGUF header (arch `deepseek4`)

- `general.name` = Deepseek-V4-Flash-0731
- `general.size_label` = 256x8.4B
- `deepseek4.block_count` = 43
- `deepseek4.context_length` = 1048576
- `deepseek4.rope.scaling.original_context_length` = 65536
- `deepseek4.rope.freq_base` = 10000
- `deepseek4.expert_count` = 256
- `deepseek4.expert_used_count` = 6
- `deepseek4.attention.sliding_window` = 128
- `general.file_type` = 23
- chat template in GGUF: yes
- MTP/nextn head keys: none

## Sampling

| setting | value | source | confidence |
|---|---|---|---|
| temperature | 1 | README only | medium |
| top_p | 0.95 | README only | medium |

## Special knobs

- thinking/reasoning mention: `1. For the Code Agent tasks among the public benchmarks above, DeepSeek-V4-Flash-0731 is evaluated with the minimal mode of DeepSeek Harness (to be released) as`

## Existing conf comparison

- MISSING `--temp 1` (not in conf)
- MISSING `--top-p 0.95` (not in conf)

## Proposed EXTRA fragment

```
--temp 1 --top-p 0.95
```

## NEEDS-REVIEW

- NEEDS-REVIEW: thinking/reasoning controls mentioned 1x in the README: decide chat-template kwargs by hand
