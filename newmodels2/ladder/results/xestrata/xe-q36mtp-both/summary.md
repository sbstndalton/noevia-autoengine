# Timing: xe-q36mtp-both

kind=xemaya img=ladder-xemaya:0.1.0-beta.1 devs=01 cfg=q36mtp-both.json gguf= ctx=32768 envx=[XEMAYA_SLOW_LINK_GPUS=1] llama_args=[] stage 2, both cards, layer split auto, slow-link card allowed

Cold requests, medians of 3 runs, max_tokens 2048, temperature 0, thinking off. First answer = first visible token (client clock). Prefill and decode = the server's own timings.

| prompt tokens | first answer s | prefill t/s | decode t/s | decode t/s (client clock) | answer tokens | cache_n | drafts offered | drafts kept | capped | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| 996 | 1.208 | 868.8 | 63.6 | 62.82 | 70 | 0 | 62 | 38 | 0 | 0 |
| 4557 | 5.794 | 792.1 | 55.9 | 55.28 | 84 | 0 | 78 | 42 | 0 | 0 |
| 16146 | 31.571 | 514.5 | 45.5 | 45.09 | 87 | 0 | 76 | 49 | 0 | 0 |
