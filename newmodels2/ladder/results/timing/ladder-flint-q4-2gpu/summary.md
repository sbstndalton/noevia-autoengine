# Timing: ladder-flint-q4-2gpu

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1001 | 1.714 | 9.903 | 606.131 | 45.681 | 372 | 0 | 0 | 0 |
| 4071 | 7.328 | 19.895 | 562.337 | 43.866 | 555 | 0 | 0 | 0 |
| 14355 | 30.483 | 41.389 | 469.523 | 40.558 | 443 | 0 | 0 | 0 |
