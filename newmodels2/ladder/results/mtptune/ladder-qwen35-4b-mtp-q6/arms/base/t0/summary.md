# Timing: ladder-qwen35-4b-mtp-q6

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 384. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1020 | None | 0.914 | 1212.123 | 37.324 | 0 | 0 | 3 | 0 |
| 4116 | None | 2.117 | 2047.039 | 36.189 | 0 | 0 | 3 | 0 |
