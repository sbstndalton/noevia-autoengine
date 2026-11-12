# intake: glm47-flash

GGUF: `/srv/noevia-models/candidates/hf-downloads/glm47-flash/GLM-4.7-Flash-UD-Q4_K_XL.gguf`

- card note: generation_config.json: not present in repo
- card note: config.json: not present in repo
## GGUF header (arch `deepseek2`)

- `general.name` = Glm-4.7-Flash
- `general.size_label` = 64x2.6B
- `deepseek2.block_count` = 47
- `deepseek2.context_length` = 202752
- `deepseek2.rope.freq_base` = 1000000
- `deepseek2.expert_used_count` = 4
- `deepseek2.leading_dense_block_count` = 1
- `deepseek2.expert_count` = 64
- `general.file_type` = 15
- chat template in GGUF: yes
- MTP/nextn head keys: none

## Sampling

| setting | value | source | confidence |
|---|---|---|---|
| top_p | 0.95 | README, first of [0.95, 1.0] | NEEDS-REVIEW |
| min_p | 0.01 | README only | medium |
| repeat_penalty | 1 | README only | medium |

## Special knobs


## Existing conf comparison

- MISSING `--top-p 0.95` (not in conf)
- MISSING `--min-p 0.01` (not in conf)
- MISSING `--repeat-penalty 1` (not in conf)

## Proposed conf lines

```
SAMPLE="--top-p 0.95"
EXTRA+=" --min-p 0.01 --repeat-penalty 1"
```

## NEEDS-REVIEW

- NEEDS-REVIEW: top_p: README lists several values [0.95, 1.0] (modes?); took the first (0.95), no generation_config value
