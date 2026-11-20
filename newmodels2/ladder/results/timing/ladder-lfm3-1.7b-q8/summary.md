# Timing: ladder-lfm3-1.7b-q8

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1009 | None | 0.199 | 5481.61 | 90.11 | 0 | 0 | 0 | 0 |
| 4106 | None | 0.747 | 5754.408 | 88.513 | 0 | 0 | 0 | 0 |
| 14376 | None | 2.71 | 5429.265 | 83.465 | 0 | 0 | 0 | 0 |
