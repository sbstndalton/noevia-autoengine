# Timing: ladder-qwen35-4b-mtp-q6

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 384. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1020 | None | 1.005 | 1093.371 | 57.695 | 0 | 0 | 3 | 0 |
| 4116 | None | 2.289 | 1888.192 | 53.712 | 0 | 0 | 3 | 0 |
