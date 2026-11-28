# Timing: ladder-gemma4-e2b-q8

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 384. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1017 | None | 0.153 | 7233.955 | 53.493 | 0 | 0 | 3 | 0 |
| 4115 | None | 0.532 | 8183.563 | 51.591 | 0 | 0 | 3 | 0 |
