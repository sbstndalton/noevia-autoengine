# Timing: ladder-qwen38-27b-q4-2gpu-tensor-kvq8

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 2.789 | 481.643 | 26.346 | 0 | 0 | 0 | 0 |
| 4104 | None | 10.496 | 503.002 | 25.276 | 0 | 0 | 0 | 0 |
| 14416 | None | 37.235 | 491.769 | 23.091 | 0 | 0 | 0 | 0 |
