# intake: qwen3.8-flash-next-q4

GGUF: `/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-q4/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf`

- card note: generation_config.json: not present in repo
- card note: config.json: not present in repo
## GGUF header (arch `qwen4exp`)

- `general.name` = Qwen3.8 Flash Next
- `general.size_label` = 512x56B
- `qwen4exp.block_count` = 48
- `qwen4exp.context_length` = 262144
- `qwen4exp.rope.freq_base` = 10000000
- `qwen4exp.expert_count` = 512
- `qwen4exp.expert_used_count` = 10
- `general.file_type` = 15
- chat template in GGUF: yes
- MTP/nextn head keys: none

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

- thinking/reasoning mention: `> Qwen3.8-Flash-Next models operate in thinking mode by default, generating thinking content signified by `<think>\n...</think>\n\n` before producing the final `
- thinking/reasoning mention: `> - Thinking Mode: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0``
- thinking/reasoning mention: `> In multi-turn agentic tasks, lower reasoning effort does not always reduce overall task completion time. Although it may produce faster per-turn responses, it`
- fork/PR note: `Alternatively, override the default values via engine startup parameters. For implementation details, refer to: [vLLM](https://github.com/vllm-project/vllm/pull`

## Existing conf comparison

- MISSING `--presence-penalty 0` (not in conf)
- MISSING `--temperature 1` (not in conf)
- MISSING `--top-k 20` (not in conf)
- MISSING `--top-p 0.95` (not in conf)
- MISSING `--min-p 0` (not in conf)
- MISSING `--repeat-penalty 1` (not in conf)

## Proposed conf lines

```
SAMPLE="--presence-penalty 0 --temperature 1 --top-k 20 --top-p 0.95"
EXTRA+=" --min-p 0 --repeat-penalty 1"
```

## NEEDS-REVIEW

- NEEDS-REVIEW: temperature: README lists several values [1.0, 0.7] (modes?); took the first (1), no generation_config value
- NEEDS-REVIEW: top_p: README lists several values [0.95, 0.8] (modes?); took the first (0.95), no generation_config value
- NEEDS-REVIEW: presence_penalty: README lists several values [0.0, 1.5] (modes?); took the first (0), no generation_config value
- NEEDS-REVIEW: thinking/reasoning controls mentioned 11x in the README: decide chat-template kwargs by hand
- NEEDS-REVIEW: README mentions a llama.cpp fork/PR/build requirement: check the image
