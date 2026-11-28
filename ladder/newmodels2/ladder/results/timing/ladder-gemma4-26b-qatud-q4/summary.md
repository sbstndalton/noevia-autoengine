# Timing: ladder-gemma4-26b-qatud-q4

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1009 | None | 1.296 | 864.855 | 32.137 | 0 | 0 | 0 | 0 |
| 4107 | None | 4.667 | 911.069 | 30.624 | 0 | 0 | 0 | 0 |
| 14504 | None | 16.048 | 921.296 | 28.72 | 0 | 0 | 0 | 0 |
