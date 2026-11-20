# Timing: ladder-lfm3-omni-2b-q8

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1009 | None | 0.195 | 5567.204 | 92.127 | 0 | 0 | 0 | 0 |
| 4106 | None | 0.743 | 5775.802 | 90.091 | 0 | 0 | 0 | 0 |
| 14376 | None | 2.672 | 5511.084 | 85.051 | 0 | 0 | 0 | 0 |
