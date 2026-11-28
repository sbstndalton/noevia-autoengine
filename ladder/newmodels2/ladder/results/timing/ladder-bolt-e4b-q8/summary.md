# Timing: ladder-bolt-e4b-q8

Cold requests (cache_prompt false), medians of 3 runs, max_tokens 2048. First answer = first visible token. Capped = the request hit max_tokens.

| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |
|---|---|---|---|---|---|---|---|---|
| 1005 | None | 0.361 | 3013.602 | 33.484 | 0 | 0 | 0 | 0 |
| 4103 | None | 1.284 | 3334.738 | 32.452 | 0 | 0 | 0 | 0 |
| 14500 | None | 4.618 | 3245.986 | 31.047 | 0 | 0 | 0 | 0 |
