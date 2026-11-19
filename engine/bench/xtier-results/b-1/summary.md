# Timing: ladder-qwen36-35b-q8-2gpu-xtb

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 4.022 | 251.421 | 32.192 | 0 | 0 | 0 | 0 |
| 4104 | None | 16.07 | 256.724 | 32.016 | 0 | 0 | 0 | 0 |
| 14416 | None | 55.662 | 259.628 | 30.605 | 0 | 0 | 0 | 0 |
