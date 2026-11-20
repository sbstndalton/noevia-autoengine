# Timing: ladder-vkprod-c2-new-ub1024

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1005 | None | 0.462 | 2266.679 | 43.23 | 0 | 0 | 0 | 0 |
| 4103 | None | 1.877 | 2228.89 | 41.302 | 0 | 0 | 0 | 0 |
| 14500 | None | 8.0 | 1862.213 | 35.884 | 0 | 0 | 0 | 0 |
