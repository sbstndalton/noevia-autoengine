# Timing: ladder-gemma4-26b-qatud-q4

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 384. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1021 | None | 1.326 | 850.103 | 40.576 | 0 | 0 | 3 | 0 |
| 4119 | None | 4.855 | 878.878 | 39.739 | 0 | 0 | 3 | 0 |
