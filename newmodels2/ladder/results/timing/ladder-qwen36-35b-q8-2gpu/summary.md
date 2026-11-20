# Timing: ladder-qwen36-35b-q8-2gpu

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 2.621 | 389.13 | 32.78 | 0 | 0 | 0 | 0 |
| 4104 | None | 10.219 | 405.371 | 32.146 | 0 | 0 | 0 | 0 |
| 14416 | None | 36.18 | 400.29 | 31.115 | 0 | 0 | 0 | 0 |
