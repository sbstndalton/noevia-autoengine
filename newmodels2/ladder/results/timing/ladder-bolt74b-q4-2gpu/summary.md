# Timing: ladder-bolt74b-q4-2gpu

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1012 | None | 5.506 | 187.637 | 16.028 | 0 | 0 | 0 | 0 |
| 4102 | None | 21.129 | 195.1 | 16.093 | 0 | 0 | 0 | 0 |
| 14354 | None | 64.744 | 220.73 | 16.084 | 0 | 0 | 0 | 0 |
