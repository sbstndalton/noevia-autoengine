# Timing: ladder-qwen38-27b-q4-2gpu-tensor

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 2.746 | 486.027 | 26.39 | 0 | 0 | 0 | 0 |
| 4104 | None | 10.408 | 504.231 | 25.295 | 0 | 0 | 0 | 0 |
| 14416 | None | 37.048 | 493.678 | 22.327 | 0 | 0 | 0 | 0 |
