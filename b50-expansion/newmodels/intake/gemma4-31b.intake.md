# intake: gemma4-31b

GGUF: `/srv/noevia-models/candidates/hf-downloads/gemma4-31b/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf`

- card note: generation_config.json: not present in repo
## GGUF header (arch `gemma4`)

- `general.size_label` = 31B
- `gemma4.block_count` = 60
- `gemma4.context_length` = 262144
- `gemma4.rope.freq_base` = 1000000
- `gemma4.rope.freq_base_swa` = 10000
- `gemma4.attention.sliding_window` = 1024
- `gemma4.attention.sliding_window_pattern` = [60 items, first ["true", "true", "true", "true"]]
- `general.file_type` = 2
- `general.name` = Gemma-4 31B IT (smart Q4_0, QAT-lossless)
- chat template in GGUF: yes
- MTP/nextn head keys: none

## Sampling

| setting | value | source | confidence |
|---|---|---|---|
| temperature | 1 | README only | medium |
| top_p | 0.95 | README only | medium |
| top_k | 64 | README only | medium |

## Special knobs

- thinking/reasoning mention: `* **Reasoning** – All models in the family are designed as highly capable reasoners, with configurable thinking modes.`
- thinking/reasoning mention: `* **Thinking** – Built-in reasoning mode that lets the model think step-by-step before answering.`
- thinking/reasoning mention: `enable_thinking=False`

## Context

- config.json max_position_embeddings: Some(262144); GGUF context_length: Some("262144")

## Existing conf comparison

- MISSING `--temp 1` (not in conf)
- MISSING `--top-k 64` (not in conf)
- MISSING `--top-p 0.95` (not in conf)

## Proposed EXTRA fragment

```
--temp 1 --top-k 64 --top-p 0.95
```

## NEEDS-REVIEW

- NEEDS-REVIEW: thinking/reasoning controls mentioned 5x in the README: decide chat-template kwargs by hand
