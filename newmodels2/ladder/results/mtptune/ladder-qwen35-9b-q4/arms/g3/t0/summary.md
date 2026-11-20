# Timing: ladder-qwen35-9b-q4

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 384. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1020 | None | 1.237 | 880.743 | 49.813 | 0 | 0 | 3 | 0 |
| 4116 | None | 3.446 | 1232.862 | 46.18 | 0 | 0 | 3 | 0 |
