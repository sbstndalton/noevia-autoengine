# Timing: ladder-gemma4-26b-qatud-q4-2gpu

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1009 | None | 1.28 | 867.628 | 32.167 | 0 | 0 | 0 | 0 |
| 4107 | None | 4.665 | 908.92 | 30.622 | 0 | 0 | 0 | 0 |
| 14504 | None | 16.08 | 919.647 | 29.18 | 0 | 0 | 0 | 0 |
