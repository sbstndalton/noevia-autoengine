# Timing: xe-q36mtp-both-spec0

kind=xemaya img=ladder-xemaya:0.1.0-beta.1 devs=01 cfg=q36mtp-both-spec0.json gguf= ctx=32768 envx=[XEMAYA_SLOW_LINK_GPUS=1] llama_args=[] stage 2, both cards, layer split auto, slow-link card allowed, --spec 0

Cold requests, medians of 3 runs, max_tokens 2048, temperature 0, thinking off. First answer = first visible token (client clock). Prefill and decode = the server's own timings.

| prompt tokens | first answer s | prefill t/s | decode t/s | decode t/s (client clock) | answer tokens | cache_n | drafts offered | drafts kept | capped | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| 996 | 1.136 | 903.2 | 43.1 | 42.37 | 62 | 0 | 0 | 0 | 0 | 0 |
| 4557 | 5.518 | 838.7 | 41.6 | 41.12 | 83 | 0 | 0 | 0 | 0 | 0 |
| 16146 | 29.674 | 548.6 | 37.4 | 36.89 | 72 | 0 | 0 | 0 | 0 | 0 |
