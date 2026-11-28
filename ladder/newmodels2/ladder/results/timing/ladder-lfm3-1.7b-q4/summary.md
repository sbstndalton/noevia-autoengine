# Timing: ladder-lfm3-1.7b-q4

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1009 | None | 0.189 | 5765.451 | 125.157 | 0 | 0 | 0 | 0 |
| 4106 | None | 0.725 | 5939.302 | 121.558 | 0 | 0 | 0 | 0 |
| 14376 | None | 2.648 | 5571.874 | 112.975 | 0 | 0 | 0 | 0 |
