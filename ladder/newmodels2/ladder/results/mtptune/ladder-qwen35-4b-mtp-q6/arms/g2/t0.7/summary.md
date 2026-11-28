# Timing: ladder-qwen35-4b-mtp-q6

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 384. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1020 | None | 0.697 | 1806.753 | 57.851 | 0 | 0 | 3 | 0 |
| 4116 | None | 2.336 | 1877.884 | 53.63 | 0 | 0 | 3 | 0 |
