# Timing: ladder-lfm3-1.7b-qad-q4

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1009 | None | 0.2 | 5482.063 | 127.999 | 0 | 0 | 0 | 0 |
| 4106 | None | 0.767 | 5600.766 | 124.046 | 0 | 0 | 0 | 0 |
| 14376 | None | 2.793 | 5219.585 | 114.329 | 0 | 0 | 0 | 0 |
