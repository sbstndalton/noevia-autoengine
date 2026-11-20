# Timing: ladder-lfm3-omni-2b-q4

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1009 | None | 0.188 | 5818.48 | 130.388 | 0 | 0 | 0 | 0 |
| 4106 | None | 0.723 | 5947.001 | 126.892 | 0 | 0 | 0 | 0 |
| 14376 | None | 2.64 | 5582.676 | 116.103 | 0 | 0 | 0 | 0 |
