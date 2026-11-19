# Timing: ladder-qwen36-35b-q8-2gpu-xta

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 2.195 | 472.123 | 32.89 | 0 | 0 | 0 | 0 |
| 4104 | None | 9.006 | 460.657 | 32.49 | 0 | 0 | 0 | 0 |
| 14416 | None | 31.428 | 461.345 | 31.368 | 0 | 0 | 0 | 0 |
