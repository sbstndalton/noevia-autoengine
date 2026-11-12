# intake: nemotron-bolt-e4b

GGUF: `/srv/noevia-models/candidates/hf-downloads/nemotron-bolt-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q8_K_XL.gguf`

- card note: generation_config.json: not present in repo
- card note: config.json: not present in repo
## GGUF header (arch `gemma4`)

- `general.name` = NVIDIA-Nemotron-3.5-Bolt-E4B
- `general.size_label` = 7.5B
- `gemma4.block_count` = 42
- `gemma4.context_length` = 131072
- `gemma4.rope.freq_base` = 1000000
- `gemma4.rope.freq_base_swa` = 10000
- `gemma4.attention.sliding_window` = 512
- `gemma4.attention.sliding_window_pattern` = [42 items, first ["true", "true", "true", "true"]]
- `general.file_type` = 7
- chat template in GGUF: yes
- MTP/nextn head keys: none

## Sampling

| setting | value | source | confidence |
|---|---|---|---|
| temperature | 1 | README only | medium |
| top_p | 0.95 | README only | medium |

## Special knobs

- thinking/reasoning mention: `| **Reasoning Mode** | Chat-template controls (`enable_thinking=True/False`) and runtime thinking budget |`
- thinking/reasoning mention: `| **Recommended Sampling** | Temperature 1.0, top_p 0.95 in both thinking modes |`
- thinking/reasoning mention: `"enable_thinking": true`

## Existing conf comparison

- MISSING `--temp 1` (not in conf)
- MISSING `--top-p 0.95` (not in conf)

## Proposed EXTRA fragment

```
--temp 1 --top-p 0.95
```

## NEEDS-REVIEW

- NEEDS-REVIEW: thinking/reasoning controls mentioned 9x in the README: decide chat-template kwargs by hand
