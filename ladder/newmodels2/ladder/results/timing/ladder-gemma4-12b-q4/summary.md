# Timing: ladder-gemma4-12b-q4

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1009 | None | 1.512 | 762.57 | 21.846 | 0 | 0 | 0 | 0 |
| 4107 | None | 5.179 | 826.677 | 20.868 | 0 | 0 | 0 | 0 |
| 14504 | None | 18.342 | 804.033 | 19.478 | 0 | 0 | 0 | 0 |
