# Timing: ladder-gemma4-e2b-q4

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1005 | None | 0.142 | 7661.287 | 79.16 | 0 | 0 | 0 | 0 |
| 4103 | None | 0.508 | 8528.78 | 75.563 | 0 | 0 | 0 | 0 |
| 14500 | None | 1.918 | 7910.894 | 69.326 | 0 | 0 | 0 | 0 |
