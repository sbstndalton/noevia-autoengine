# intake: qwen3-coder-next

GGUF: `/srv/noevia-models/candidates/hf-downloads/qwen3-coder-next/Qwen3-Coder-Next-UD-IQ4_XS.gguf`

- card note: generation_config.json: not present in repo
- card note: config.json: not present in repo
## GGUF header (arch `qwen3next`)

- `general.name` = Qwen3-Coder-Next
- `general.size_label` = 512x2.5B
- `qwen3next.block_count` = 48
- `qwen3next.context_length` = 262144
- `qwen3next.rope.freq_base` = 5000000
- `qwen3next.expert_count` = 512
- `qwen3next.expert_used_count` = 10
- `general.file_type` = 30
- chat template in GGUF: yes
- MTP/nextn head keys: none

## Sampling

| setting | value | source | confidence |
|---|---|---|---|
| temperature | 1 | README only | medium |
| top_p | 0.95 | README only | medium |
| top_k | 40 | README only | medium |

## Special knobs

- thinking/reasoning mention: `**NOTE: This model supports only non-thinking mode and does not generate ``<think></think>`` blocks in its output. Meanwhile, specifying `enable_thinking=False``

## Existing conf comparison

- MISSING `--temp 1` (not in conf)
- MISSING `--top-k 40` (not in conf)
- MISSING `--top-p 0.95` (not in conf)

## Proposed EXTRA fragment

```
--temp 1 --top-k 40 --top-p 0.95
```

## NEEDS-REVIEW

- NEEDS-REVIEW: thinking/reasoning controls mentioned 1x in the README: decide chat-template kwargs by hand
