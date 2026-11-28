# Timing: ladder-sensenova-loop-9b-q4-2gpu-mtp

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 2.338 | 451.381 | 15.666 | 0 | 0 | 0 | 0 |
| 4104 | None | 9.055 | 460.57 | 16.97 | 0 | 0 | 0 | 0 |
| 14416 | None | 31.528 | 461.286 | 16.545 | 0 | 0 | 0 | 0 |
