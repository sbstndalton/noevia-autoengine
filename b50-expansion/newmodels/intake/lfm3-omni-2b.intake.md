# intake: lfm3-omni-2b

GGUF: `/srv/noevia-models/candidates/hf-downloads/lfm3-omni-2b/LFM3-Omni-2B-Q8_0.gguf`

- card note: generation_config.json: not present in repo
- card note: config.json: not present in repo
## GGUF header (arch `lfm3`)

- `general.name` = LFM3 Omni 2B
- `general.size_label` = 2B
- `lfm3.block_count` = 24
- `lfm3.context_length` = 128000
- `lfm3.rope.freq_base` = 1000000
- `lfm3.rope.freq_base_swa` = 10000
- `lfm3.attention.sliding_window_pattern` = [24 items, first ["false", "false", "false", "false"]]
- `lfm3.attention.sliding_window` = 256
- `general.file_type` = 7
- chat template in GGUF: yes
- MTP/nextn head keys: none

## Sampling

| setting | value | source | confidence |
|---|---|---|---|
| temperature | 0 | README, first of [0.0, 0.4] | NEEDS-REVIEW |
| repeat_penalty | 1.2 | README only | medium |

## Special knobs

- thinking/reasoning mention: `LFM3-Omni-2B is a non-reasoning model: with `llama serve`, use `--reasoning off`. Start a web chat UI and an OpenAI-compatible API at `http://localhost:8080`:`

## Existing conf comparison

- MISSING `--repeat-penalty 1.2` (not in conf)
- MISSING `--temp 0` (not in conf)

## Proposed EXTRA fragment

```
--repeat-penalty 1.2 --temp 0
```

## NEEDS-REVIEW

- NEEDS-REVIEW: temperature: README lists several values [0.0, 0.4] (modes?); took the first (0), no generation_config value
- NEEDS-REVIEW: thinking/reasoning controls mentioned 1x in the README: decide chat-template kwargs by hand
