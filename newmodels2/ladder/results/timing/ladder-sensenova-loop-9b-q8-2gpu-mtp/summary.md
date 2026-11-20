# Timing: ladder-sensenova-loop-9b-q8-2gpu-mtp

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 2.372 | 440.593 | 13.345 | 0 | 0 | 0 | 0 |
| 4104 | None | 9.166 | 454.584 | 14.353 | 0 | 0 | 0 | 0 |
| 14416 | None | 32.054 | 454.149 | 14.175 | 0 | 0 | 0 | 0 |
