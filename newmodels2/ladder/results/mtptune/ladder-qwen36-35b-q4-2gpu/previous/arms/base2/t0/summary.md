# Timing: ladder-qwen36-35b-q4-2gpu

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 384. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1020 | None | 1.609 | 670.858 | 42.093 | 0 | 0 | 3 | 0 |
| 4116 | None | 4.143 | 1017.615 | 41.069 | 0 | 0 | 3 | 0 |
