# Timing: ladder-qwen36-35b-q8-2gpu-xto

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 3.578 | 290.473 | 26.523 | 0 | 0 | 0 | 0 |
| 4104 | None | 13.761 | 300.084 | 26.312 | 0 | 0 | 0 | 0 |
| 14416 | None | 50.003 | 289.057 | 25.639 | 0 | 0 | 0 | 0 |
