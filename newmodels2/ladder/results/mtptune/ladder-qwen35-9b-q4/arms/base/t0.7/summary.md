# Timing: ladder-qwen35-9b-q4

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 384. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1020 | None | 0.912 | 1273.787 | 29.93 | 0 | 0 | 3 | 0 |
| 4116 | None | 3.263 | 1318.708 | 29.259 | 0 | 0 | 3 | 0 |
