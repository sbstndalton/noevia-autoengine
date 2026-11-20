# Timing: ladder-gemma4-12b-q8

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1009 | None | 1.56 | 729.455 | 12.922 | 0 | 0 | 0 | 0 |
| 4107 | None | 5.264 | 811.509 | 12.542 | 0 | 0 | 0 | 0 |
| 14504 | None | 18.372 | 802.76 | 12.026 | 0 | 0 | 0 | 0 |
