# Timing: ladder-vkprod-a-old-ub512

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1005 | None | 1.716 | 602.957 | 44.444 | 0 | 0 | 0 | 0 |
| 4103 | None | 17.309 | 237.696 | 42.535 | 0 | 0 | 0 | 0 |
| 14500 | None | 193.913 | 74.863 | 35.976 | 0 | 0 | 0 | 0 |
