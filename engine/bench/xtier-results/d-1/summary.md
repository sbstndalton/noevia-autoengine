# Timing: ladder-qwen36-35b-q8-2gpu-xtd

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 4.398 | 235.093 | 30.772 | 0 | 0 | 0 | 0 |
| 4104 | None | 17.542 | 235.621 | 29.98 | 0 | 0 | 0 | 0 |
| 14416 | None | 58.262 | 247.983 | 28.266 | 0 | 0 | 0 | 0 |
