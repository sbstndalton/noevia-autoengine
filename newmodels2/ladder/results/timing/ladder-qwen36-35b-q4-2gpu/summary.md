# Timing: ladder-qwen36-35b-q4-2gpu

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 1.079 | 995.288 | 42.257 | 0 | 0 | 0 | 0 |
| 4104 | None | 4.064 | 1033.18 | 41.274 | 0 | 0 | 0 | 0 |
| 14416 | None | 14.313 | 1020.338 | 39.343 | 0 | 0 | 0 | 0 |
