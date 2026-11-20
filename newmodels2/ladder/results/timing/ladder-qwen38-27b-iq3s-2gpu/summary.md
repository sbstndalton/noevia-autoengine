# Timing: ladder-qwen38-27b-iq3s-2gpu

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 3.153 | 337.329 | 9.174 | 0 | 0 | 0 | 0 |
| 4104 | None | 12.126 | 344.393 | 8.788 | 0 | 0 | 0 | 0 |
| 14416 | None | 43.476 | 335.223 | 8.03 | 0 | 0 | 0 | 0 |
