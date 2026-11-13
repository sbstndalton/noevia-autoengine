# intake: qwen3.8-flash-next-iq3xxs

GGUF: `/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`

- card note: generation_config.json: not present in repo
- card note: config.json: not present in repo
## GGUF header (arch `qwen4exp`)

- `general.name` = Qwen3.8-Flash-Next GSQ-RCO
- `general.size_label` = 512x56B
- `qwen4exp.block_count` = 48
- `qwen4exp.context_length` = 262144
- `qwen4exp.rope.freq_base` = 10000000
- `qwen4exp.expert_count` = 512
- `qwen4exp.expert_used_count` = 10
- `general.file_type` = 23
- chat template in GGUF: yes
- MTP/nextn head keys: none

## Sampling

| setting | value | source | confidence |
|---|---|---|---|

## Special knobs


## Existing conf comparison

- conf already contains every recommended flag

## Proposed conf lines

```
SAMPLE=""
EXTRA+=" "
```

## NEEDS-REVIEW

none
