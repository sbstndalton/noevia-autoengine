# Timing: ladder-gemma4-e4b-q8

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1005 | None | 0.362 | 3010.821 | 30.889 | 0 | 0 | 0 | 0 |
| 4103 | None | 1.278 | 3353.299 | 30.011 | 0 | 0 | 0 | 0 |
| 14500 | None | 4.565 | 3283.561 | 28.821 | 0 | 0 | 0 | 0 |
