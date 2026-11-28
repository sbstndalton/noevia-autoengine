# intake: mellum21-12b

GGUF: `/srv/noevia-models/candidates/hf-downloads/mellum21-12b/Mellum2.1-12B-A2.5B-Thinking-Q8_0.gguf`

- card note: generation_config.json: not present in repo
- card note: config.json: not present in repo
## GGUF header (arch `mellum`)

- `general.name` = Mellum2.1-12B-A2.5B-Thinking
- `general.size_label` = 64x1.2B
- `mellum.block_count` = 28
- `mellum.context_length` = 131072
- `mellum.rope.scaling.original_context_length` = 8192
- `mellum.rope.freq_base` = 500000
- `mellum.rope.freq_base_swa` = 500000
- `mellum.expert_count` = 64
- `mellum.expert_used_count` = 8
- `mellum.attention.sliding_window` = 1024
- `mellum.attention.sliding_window_pattern` = [28 items, first ["true", "true", "true", "false"]]
- `general.file_type` = 7
- chat template in GGUF: yes
- MTP/nextn head keys: none

## Sampling

| setting | value | source | confidence |
|---|---|---|---|
| temperature | 0.6 | README only | medium |
| top_p | 0.95 | README only | medium |
| top_k | 20 | README only | medium |

## Special knobs

- thinking/reasoning mention: `Mellum2.1 Thinking is a Mixture-of-Experts reasoning model (64 experts, 8`
- thinking/reasoning mention: `inside `<think>...</think>` blocks before the final answer. For the full model`
- fork/PR note: `[benchmarks](https://github.com/ggml-org/llama.cpp/pull/30612) of this head`

## Existing conf comparison

- MISSING `--temp 0.6` (not in conf)
- MISSING `--top-k 20` (not in conf)
- MISSING `--top-p 0.95` (not in conf)

## Proposed EXTRA fragment

```
--temp 0.6 --top-k 20 --top-p 0.95
```

## NEEDS-REVIEW

- NEEDS-REVIEW: thinking/reasoning controls mentioned 2x in the README: decide chat-template kwargs by hand
- NEEDS-REVIEW: README mentions a llama.cpp fork/PR/build requirement: check the image
