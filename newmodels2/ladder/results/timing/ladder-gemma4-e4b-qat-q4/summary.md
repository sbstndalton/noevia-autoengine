# Timing: ladder-gemma4-e4b-qat-q4

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1005 | None | 0.358 | 3043.601 | 51.813 | 0 | 0 | 0 | 0 |
| 4103 | None | 1.318 | 3255.08 | 49.483 | 0 | 0 | 0 | 0 |
| 14500 | None | 4.756 | 3156.438 | 45.962 | 0 | 0 | 0 | 0 |
