# intake: nemotron-bolt-74b

GGUF: `/srv/noevia-models/candidates/hf-downloads/nemotron-bolt-74b/UD-Q4_K_XL/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-UD-Q4_K_XL-00001-of-00003.gguf`

- card note: generation_config.json: not present in repo
- card note: config.json: not present in repo
## GGUF header (arch `nemotron_h_moe`)

- `general.name` = NVIDIA-Nemotron-3.5-Bolt-74B-A9B
- `general.size_label` = 345x8.1B
- `nemotron_h_moe.block_count` = 88
- `nemotron_h_moe.context_length` = 262144
- `nemotron_h_moe.expert_count` = 496
- `nemotron_h_moe.expert_used_count` = [88 items, first ["0", "9", "0", "9"]]
- `general.file_type` = 15
- chat template in GGUF: yes
- MTP/nextn head keys: none

## Sampling

| setting | value | source | confidence |
|---|---|---|---|
| temperature | 1 | README only | medium |
| top_p | 0.95 | README only | medium |

## Special knobs

- thinking/reasoning mention: `| **Reasoning Mode** | Chat-template controls (`enable_thinking=True/False`), inherited from the Super 3.5 VL client |`
- thinking/reasoning mention: `| Synthetic Science Reasoning Effort Medium | Text | 502,722 | [science-reasoning-effort-medium-v0] | Undisclosed |`

## Existing conf comparison

- MISSING `--temp 1` (not in conf)
- MISSING `--top-p 0.95` (not in conf)

## Proposed EXTRA fragment

```
--temp 1 --top-p 0.95
```

## NEEDS-REVIEW

- NEEDS-REVIEW: thinking/reasoning controls mentioned 2x in the README: decide chat-template kwargs by hand
