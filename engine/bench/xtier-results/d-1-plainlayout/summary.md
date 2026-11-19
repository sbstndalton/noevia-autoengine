# Timing: ladder-qwen36-35b-q8-2gpu-xtd

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 4.037 | 250.597 | 22.701 | 0 | 0 | 0 | 0 |
| 4104 | None | 15.76 | 261.808 | 22.648 | 0 | 0 | 0 | 0 |
| 14416 | None | 53.542 | 269.785 | 22.057 | 0 | 0 | 0 | 0 |
