# Timing: ladder-qwen36-35b-q8-2gpu-xtc

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 5.353 | 188.347 | 32.324 | 0 | 0 | 0 | 0 |
| 4104 | None | 20.941 | 196.79 | 31.329 | 0 | 0 | 0 | 0 |
| 14416 | None | 75.462 | 191.335 | 30.07 | 0 | 0 | 0 | 0 |
