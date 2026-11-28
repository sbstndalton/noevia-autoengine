# intake: nemotron-dory-4b

GGUF: `/srv/noevia-models/candidates/hf-downloads/nemotron-dory-4b/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf`

- card note: generation_config.json: not present in repo
- card note: config.json: not present in repo
## GGUF header (arch `dory`)

- `general.name` = Ss Rl 0927 Rl0923S200 Gbs6144 Lc030 Identity20 Nos35 Cp8 Bf16Kv Lr2E 6_iter21
- `general.size_label` = 4.0B
- `dory.block_count` = 72
- `dory.context_length` = 262144
- `dory.rope.freq_base` = 10000000
- `dory.attention.sliding_window` = 1024
- `dory.num_loops` = 4
- `dory.rope.freq_base_2` = 10000
- `general.file_type` = 17
- chat template in GGUF: yes
- MTP/nextn head keys: none

## Sampling

| setting | value | source | confidence |
|---|---|---|---|
| temperature | 1 | README only | medium |
| top_p | 0.95 | README only | medium |
| top_k | 0 | README only | medium |
| min_p | 0 | README only | medium |
| repeat_penalty | 1 | README only | medium |

## Special knobs

- README launch command sets `--override-kv dory.num_loops=int:2` (high)
  - GGUF default for `dory.num_loops`: 4
- README launch command sets `--override-kv dory.recurrent_kv_cache_mode=str:per_loop` (high)
  - GGUF default for `dory.recurrent_kv_cache_mode`: per_loop
- `dory.num_loops` default 4; README loop mentions: ["1", "2", "4"]
- fork/PR note: `**Note:** Dory support in llama.cpp is available in [ggml-org/llama.cpp#30306](https://github.com/ggml-org/llama.cpp/pull/30306). Until it is included in a llam`

## Existing conf comparison

- MISSING `--temperature 1` (not in conf)
- MISSING `--top-k 0` (not in conf)
- MISSING `--top-p 0.95` (not in conf)
- MISSING `--min-p 0` (not in conf)
- MISSING `--repeat-penalty 1` (not in conf)
- MISSING `--override-kv dory.recurrent_kv_cache_mode=str:per_loop` (not in conf)

## Proposed conf lines

```
SAMPLE="--temperature 1 --top-k 0 --top-p 0.95"
EXTRA+=" --min-p 0 --repeat-penalty 1 --override-kv dory.num_loops=int:2 --override-kv dory.recurrent_kv_cache_mode=str:per_loop"
```

## NEEDS-REVIEW

- NEEDS-REVIEW: README mentions a llama.cpp fork/PR/build requirement: check the image
