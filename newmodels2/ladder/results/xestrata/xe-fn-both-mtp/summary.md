# Timing: xe-fn-both-mtp

kind=xemaya img=ladder-xemaya:0.1.0-beta.1 devs=01 cfg=fn-both-mtp.json gguf= ctx=32768 envx=[] llama_args=[] stage 2, both cards, layer split auto, mmap experts + 12 GiB RAM copy, MTP drafting --spec 4

Cold requests, medians of 2 runs, max_tokens 512, temperature 0, thinking off. First answer = first visible token (client clock). Prefill and decode = the server's own timings.

| prompt tokens | first answer s | prefill t/s | decode t/s | decode t/s (client clock) | answer tokens | cache_n | drafts offered | drafts kept | capped | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| 3825.5 | 10.377 | 371.5 | 28.35 | 28.425 | 77.0 | 0.0 | 68.0 | 46.0 | 0 | 0 |
| 14303.0 | 24.558 | 584.35 | 27.25 | 27.365 | 74.5 | 0.0 | 67.0 | 40.5 | 0 | 0 |
| 26992.5 | 41.146 | 657.25 | 28.65 | 28.76 | 72.0 | 0.0 | 63.0 | 40.0 | 0 | 0 |
