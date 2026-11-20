# Timing: xe-q36mtp-gpu1

kind=xemaya img=ladder-xemaya:0.1.0-beta.1 devs=1 cfg=q36mtp.json gguf= ctx=32768 envx=[] llama_args=[] stage 1, GPU1 only, MTP file, drafting at the engine default

Cold requests, medians of 3 runs, max_tokens 2048, temperature 0, thinking off. First answer = first visible token (client clock). Prefill and decode = the server's own timings.

| prompt tokens | first answer s | prefill t/s | decode t/s | decode t/s (client clock) | answer tokens | cache_n | drafts offered | drafts kept | capped | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| 996 | 1.824 | 551.5 | 57.4 | 56.96 | 70 | 0 | 60 | 39 | 0 | 0 |
| 4557 | 5.809 | 790.5 | 58.0 | 57.43 | 83 | 0 | 74 | 43 | 0 | 0 |
| 16146 | 32.835 | 495.6 | 44.2 | 43.78 | 85 | 0 | 74 | 46 | 0 | 0 |
