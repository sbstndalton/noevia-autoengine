# Timing: ladder-gemma4-26b-qatud-q4

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 384. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1021 | None | 1.324 | 851.671 | 35.779 | 0 | 0 | 3 | 0 |
| 4119 | None | 4.846 | 880.877 | 35.368 | 0 | 0 | 3 | 0 |
