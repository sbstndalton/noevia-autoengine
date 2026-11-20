# Timing: ladder-qwen36-35b-q4-2gpu

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 384. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1020 | None | 1.917 | 544.683 | 43.491 | 0 | 0 | 3 | 0 |
| 4116 | None | 5.535 | 754.562 | 42.601 | 0 | 0 | 3 | 0 |
