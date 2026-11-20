# Timing: ladder-qwen35-4b-q8

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 0.565 | 2008.137 | 28.874 | 0 | 0 | 0 | 0 |
| 4104 | None | 2.065 | 2092.265 | 28.348 | 0 | 0 | 0 | 0 |
| 14416 | None | 7.348 | 2034.758 | 27.028 | 0 | 0 | 0 | 0 |
