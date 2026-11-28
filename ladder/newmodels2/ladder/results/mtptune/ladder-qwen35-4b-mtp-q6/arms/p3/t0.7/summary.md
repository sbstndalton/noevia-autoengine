# Timing: ladder-qwen35-4b-mtp-q6

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 384. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1020 | None | 0.979 | 1124.752 | 60.736 | 0 | 0 | 3 | 0 |
| 4116 | None | 2.283 | 1890.581 | 58.309 | 0 | 0 | 3 | 0 |
