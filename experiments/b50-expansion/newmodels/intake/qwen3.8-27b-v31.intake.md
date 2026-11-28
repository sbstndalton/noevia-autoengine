# intake: qwen3.8-27b-v31

GGUF: `/srv/noevia-models/candidates/hf-downloads/qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf`

- card note: generation_config.json: not present in repo
## GGUF header (arch `qwen35`)

- `general.name` = Qwen3.8-27B
- `general.size_label` = 27B
- `qwen35.block_count` = 65
- `qwen35.context_length` = 262144
- `qwen35.rope.freq_base` = 10000000
- `qwen35.nextn_predict_layers` = 1
- `general.file_type` = 15
- chat template in GGUF: yes
- MTP/nextn head keys: 1 key(s)

## Sampling

| setting | value | source | confidence |
|---|---|---|---|
| temperature | 1 | README, first of [1.0, 0.7] | NEEDS-REVIEW |
| top_p | 0.95 | README, first of [0.95, 0.8] | NEEDS-REVIEW |
| top_k | 20 | README only | medium |
| min_p | 0 | README only | medium |
| repeat_penalty | 1 | README only | medium |
| presence_penalty | 0 | README, first of [0.0, 1.5] | NEEDS-REVIEW |

## Special knobs

- thinking/reasoning mention: `- **Flexible Thinking Control**: Thinking mode is on by default and can be disabled per request; reasoning depth can be tuned with `reasoning_effort`, and reaso`
- thinking/reasoning mention: `- Thinking Mode: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0``

## Context

- config.json max_position_embeddings: Some(262144); GGUF context_length: Some("262144")

## Proposed conf lines

```
SAMPLE="--presence-penalty 0 --temperature 1 --top-k 20 --top-p 0.95"
EXTRA+=" --min-p 0 --repeat-penalty 1"
```

## NEEDS-REVIEW

- NEEDS-REVIEW: temperature: README lists several values [1.0, 0.7] (modes?); took the first (1), no generation_config value
- NEEDS-REVIEW: top_p: README lists several values [0.95, 0.8] (modes?); took the first (0.95), no generation_config value
- NEEDS-REVIEW: presence_penalty: README lists several values [0.0, 1.5] (modes?); took the first (0), no generation_config value
- NEEDS-REVIEW: thinking/reasoning controls mentioned 2x in the README: decide chat-template kwargs by hand
