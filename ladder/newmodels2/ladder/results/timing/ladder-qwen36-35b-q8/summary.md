# Timing: ladder-qwen36-35b-q8

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 3.5 | 289.729 | 32.183 | 0 | 0 | 0 | 0 |
| 4104 | None | 13.932 | 296.498 | 31.673 | 0 | 0 | 0 | 0 |
| 14416 | None | 49.608 | 291.492 | 30.32 | 0 | 0 | 0 | 0 |
