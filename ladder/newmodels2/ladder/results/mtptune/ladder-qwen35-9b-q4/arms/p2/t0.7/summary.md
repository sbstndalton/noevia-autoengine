# Timing: ladder-qwen35-9b-q4

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 384. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1020 | None | 1.232 | 884.032 | 47.491 | 0 | 0 | 3 | 0 |
| 4116 | None | 3.457 | 1231.11 | 47.57 | 0 | 0 | 3 | 0 |
