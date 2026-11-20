# Timing: ladder-gemma4-e2b-q8

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1005 | None | 0.148 | 7212.936 | 54.772 | 0 | 0 | 0 | 0 |
| 4103 | None | 0.515 | 8379.341 | 52.734 | 0 | 0 | 0 | 0 |
| 14500 | None | 1.897 | 8000.589 | 49.637 | 0 | 0 | 0 | 0 |
