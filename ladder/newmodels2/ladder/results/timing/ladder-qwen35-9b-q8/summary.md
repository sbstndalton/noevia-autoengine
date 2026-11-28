# Timing: ladder-qwen35-9b-q8

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 0.842 | 1293.007 | 16.562 | 0 | 0 | 0 | 0 |
| 4104 | None | 3.15 | 1344.466 | 16.376 | 0 | 0 | 0 | 0 |
| 14416 | None | 11.079 | 1323.747 | 15.924 | 0 | 0 | 0 | 0 |
