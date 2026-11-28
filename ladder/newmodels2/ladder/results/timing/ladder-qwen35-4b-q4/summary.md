# Timing: ladder-qwen35-4b-q4

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 0.552 | 2036.494 | 48.031 | 0 | 0 | 0 | 0 |
| 4104 | None | 2.057 | 2091.288 | 46.54 | 0 | 0 | 0 | 0 |
| 14416 | None | 7.368 | 2015.862 | 43.005 | 0 | 0 | 0 | 0 |
