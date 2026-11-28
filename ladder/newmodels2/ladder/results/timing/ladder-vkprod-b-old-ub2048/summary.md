# Timing: ladder-vkprod-b-old-ub2048

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1005 | None | 1.663 | 620.122 | 43.424 | 0 | 0 | 0 | 0 |
| 4103 | None | 17.276 | 238.241 | 39.292 | 0 | 0 | 0 | 0 |
| None | None | None | None | None | None | 0 | 0 | 1 |
