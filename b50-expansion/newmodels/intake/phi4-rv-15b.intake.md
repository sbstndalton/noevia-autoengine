# intake: phi4-rv-15b

GGUF: `/srv/noevia-models/candidates/hf-downloads/phi4-rv-15b/ggml-phi-4-reasoning-vision-15b-q4_k.gguf`

- card note: generation_config.json: not present in repo
- card note: config.json: not present in repo
## GGUF header (arch `phi3`)

- `general.name` = microsoft/Phi-4-reasoning-vision-15B
- `general.size_label` = 15B
- `phi3.context_length` = 32768
- `phi3.rope.scaling.original_context_length` = 32768
- `phi3.block_count` = 40
- `phi3.rope.freq_base` = 500000
- `phi3.attention.sliding_window` = 0
- `general.file_type` = 15
- chat template in GGUF: yes
- MTP/nextn head keys: none

## Sampling

| setting | value | source | confidence |
|---|---|---|---|

## Special knobs

- thinking/reasoning mention: `**Phi-4-reasoning-vision and the lessons of training a multimodal reasoning model**`
- fork/PR note: `Upstream PR: https://github.com/ggml-org/llama.cpp/pull/20168`

## Existing conf comparison

- conf already contains every recommended flag

## Proposed EXTRA fragment

```

```

## NEEDS-REVIEW

- NEEDS-REVIEW: thinking/reasoning controls mentioned 1x in the README: decide chat-template kwargs by hand
- NEEDS-REVIEW: README mentions a llama.cpp fork/PR/build requirement: check the image
