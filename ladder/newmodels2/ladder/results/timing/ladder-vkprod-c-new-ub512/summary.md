# Timing: ladder-vkprod-c-new-ub512

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1005 | None | 0.487 | 2149.859 | 43.523 | 0 | 0 | 0 | 0 |
| 4103 | None | 1.928 | 2177.605 | 42.066 | 0 | 0 | 0 | 0 |
| 14500 | None | 8.152 | 1824.335 | 36.419 | 0 | 0 | 0 | 0 |
