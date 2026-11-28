# Timing: ladder-qwen35-4b-mtp-q6

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 384. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1020 | None | 0.988 | 1114.605 | 57.29 | 0 | 0 | 3 | 0 |
| 4116 | None | 2.292 | 1885.109 | 56.191 | 0 | 0 | 3 | 0 |
