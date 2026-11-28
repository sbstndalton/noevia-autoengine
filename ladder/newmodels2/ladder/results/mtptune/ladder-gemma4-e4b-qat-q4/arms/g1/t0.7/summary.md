# Timing: ladder-gemma4-e4b-qat-q4

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 384. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1017 | None | 0.379 | 3008.546 | 73.339 | 0 | 0 | 3 | 0 |
| 4115 | None | 1.418 | 3016.568 | 71.001 | 0 | 0 | 3 | 0 |
