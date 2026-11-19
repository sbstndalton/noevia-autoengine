# Timing: ladder-qwen36-35b-q8-2gpu-xtd

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 2.221 | 471.805 | 34.055 | 0 | 0 | 3 | 0 |
| 4104 | None | 9.037 | 459.166 | 33.661 | 0 | 0 | 3 | 0 |
| 14416 | None | 30.724 | 471.373 | 32.756 | 0 | 0 | 3 | 0 |
