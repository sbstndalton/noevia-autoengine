# Timing: xe-fn-both

kind=xemaya img=ladder-xemaya:0.1.0-beta.1 devs=01 cfg=fn-both.json gguf= ctx=32768 envx=[] llama_args=[] stage 2, both cards, layer split auto, mmap experts + 12 GiB RAM copy, no MTP layer, --spec 2

Cold requests, medians of 2 runs, max_tokens 512, temperature 0, thinking off. First answer = first visible token (client clock). Prefill and decode = the server's own timings.

| prompt tokens | first answer s | prefill t/s | decode t/s | decode t/s (client clock) | answer tokens | cache_n | drafts offered | drafts kept | capped | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| 3825.5 | 13.429 | 289.4 | 12.2 | 12.16 | 81.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| 14303.0 | 31.487 | 455.95 | 13.6 | 13.56 | 74.5 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| 26992.5 | 57.317 | 471.95 | 14.7 | 14.64 | 74.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
