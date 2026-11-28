# Timing: ladder-qwen35-9b-q4

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 0.816 | 1330.633 | 30.543 | 0 | 0 | 0 | 0 |
| 4104 | None | 3.101 | 1365.27 | 29.849 | 0 | 0 | 0 | 0 |
| 14416 | None | 11.071 | 1330.299 | 28.331 | 0 | 0 | 0 | 0 |
