# Timing: ladder-bolt-e4b-q4

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1005 | None | 0.344 | 3173.47 | 43.276 | 0 | 0 | 0 | 0 |
| 4103 | None | 1.242 | 3457.961 | 41.685 | 0 | 0 | 0 | 0 |
| 14500 | None | 4.476 | 3353.529 | 39.245 | 0 | 0 | 0 | 0 |
