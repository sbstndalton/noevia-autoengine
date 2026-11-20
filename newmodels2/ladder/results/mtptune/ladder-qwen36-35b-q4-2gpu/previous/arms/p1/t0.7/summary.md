# Timing: ladder-qwen36-35b-q4-2gpu

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 384. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1020 | None | 1.71 | 623.944 | 42.854 | 0 | 0 | 3 | 0 |
| 4116 | None | 4.8 | 872.15 | 41.628 | 0 | 0 | 3 | 0 |
