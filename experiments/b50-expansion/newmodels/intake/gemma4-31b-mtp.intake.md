# intake: gemma4-31b-mtp

GGUF: `/srv/noevia-models/candidates/hf-downloads/gemma4-31b-mtp/mtp-gemma-4-31B-it.gguf`

- card note: generation_config.json: not present in repo
## GGUF header (arch `gemma4-assistant`)

- `general.name` = 31B Assistant
- `general.size_label` = 470M
- `gemma4-assistant.block_count` = 4
- `gemma4-assistant.context_length` = 131072
- `gemma4-assistant.rope.freq_base` = 1000000
- `gemma4-assistant.rope.freq_base_swa` = 10000
- `general.file_type` = 32
- `gemma4-assistant.attention.sliding_window` = 1024
- `gemma4-assistant.attention.sliding_window_pattern` = [4 items, first ["true", "true", "true", "false"]]
- `gemma4-assistant.nextn_predict_layers` = 4
- chat template in GGUF: yes
- MTP/nextn head keys: 1 key(s)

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

- config.json max_position_embeddings: Some(262144); GGUF context_length: Some("131072")

## Proposed EXTRA fragment

```
--temp 1 --top-k 64 --top-p 0.95
```

## NEEDS-REVIEW

- NEEDS-REVIEW: thinking/reasoning controls mentioned 5x in the README: decide chat-template kwargs by hand
- NEEDS-REVIEW: context: config.json 262144 vs GGUF 131072
