# Timing: ladder-vkprod-d-new-ub2048

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1005 | None | 0.462 | 2269.78 | 43.46 | 0 | 0 | 0 | 0 |
| 4103 | None | 2.055 | 2020.56 | 39.804 | 0 | 0 | 0 | 0 |
| 14500 | None | 8.628 | 1724.98 | 34.744 | 0 | 0 | 0 | 0 |
