# Timing: ladder-gemma4-12b-qatud-q4

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1009 | None | 1.559 | 731.195 | 23.639 | 0 | 0 | 0 | 0 |
| 4107 | None | 5.761 | 740.079 | 22.522 | 0 | 0 | 0 | 0 |
| 14504 | None | 19.341 | 761.442 | 21.171 | 0 | 0 | 0 | 0 |
