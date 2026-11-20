# Timing: ladder-gemma4-e4b-q4

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1005 | None | 0.345 | 3154.366 | 46.551 | 0 | 0 | 0 | 0 |
| 4103 | None | 1.256 | 3422.221 | 44.665 | 0 | 0 | 0 | 0 |
| 14500 | None | 4.573 | 3289.413 | 41.911 | 0 | 0 | 0 | 0 |
