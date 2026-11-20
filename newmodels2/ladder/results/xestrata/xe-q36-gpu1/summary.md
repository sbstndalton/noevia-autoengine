# Timing: xe-q36-gpu1

kind=xemaya img=ladder-xemaya:0.1.0-beta.1 devs=1 cfg=q36.json gguf= ctx=32768 envx=[] llama_args=[] stage 1, GPU1 only, no MTP head in the file

Cold requests, medians of 3 runs, max_tokens 2048, temperature 0, thinking off. First answer = first visible token (client clock). Prefill and decode = the server's own timings.

| prompt tokens | first answer s | prefill t/s | decode t/s | decode t/s (client clock) | answer tokens | cache_n | drafts offered | drafts kept | capped | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| 996 | 1.733 | 594.0 | 39.2 | 38.53 | 59 | 0 | 0 | 0 | 0 | 0 |
| 4557 | 5.525 | 831.2 | 38.3 | 37.7 | 73 | 0 | 0 | 0 | 0 | 0 |
| 16146 | 30.646 | 530.6 | 35.3 | 34.86 | 73 | 0 | 0 | 0 | 0 | 0 |
