# Timing: ladder-flashnext-iq3xxs-2gpu-mtphead

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1008 | None | 11.528 | 87.215 | 17.294 | 0 | 0 | 0 | 0 |
| 4104 | None | 28.255 | 146.324 | 17.68 | 0 | 0 | 0 | 0 |
| 14416 | None | 107.905 | 134.136 | 15.821 | 0 | 0 | 0 | 0 |
