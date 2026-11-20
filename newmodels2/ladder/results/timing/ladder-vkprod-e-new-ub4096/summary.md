# Timing: ladder-vkprod-e-new-ub4096

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1005 | None | 0.461 | 2275.872 | 43.945 | 0 | 0 | 0 | 0 |
| 4103 | None | 2.455 | 1686.459 | 38.464 | 0 | 0 | 0 | 0 |
| 14500 | None | 9.93 | 1490.163 | 33.53 | 0 | 0 | 0 | 0 |
