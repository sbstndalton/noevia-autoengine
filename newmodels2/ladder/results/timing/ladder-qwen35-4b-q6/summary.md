# Timing: ladder-qwen35-4b-q6

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 0.562 | 1990.804 | 36.994 | 0 | 0 | 0 | 0 |
| 4104 | None | 2.11 | 2044.148 | 36.066 | 0 | 0 | 0 | 0 |
| 14416 | None | 7.516 | 1980.595 | 33.923 | 0 | 0 | 0 | 0 |
