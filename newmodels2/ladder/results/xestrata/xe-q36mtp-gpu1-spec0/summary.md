# Timing: xe-q36mtp-gpu1-spec0

kind=xemaya img=ladder-xemaya:0.1.0-beta.1 devs=1 cfg=q36mtp-spec0.json gguf= ctx=32768 envx=[] llama_args=[] stage 1, GPU1 only, MTP file, --spec 0 (no drafting)

Cold requests, medians of 3 runs, max_tokens 2048, temperature 0, thinking off. First answer = first visible token (client clock). Prefill and decode = the server's own timings.

| prompt tokens | first answer s | prefill t/s | decode t/s | decode t/s (client clock) | answer tokens | cache_n | drafts offered | drafts kept | capped | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| 996 | 1.246 | 823.0 | 41.7 | 40.98 | 58 | 0 | 0 | 0 | 0 | 0 |
| 4557 | 5.286 | 869.0 | 41.3 | 40.65 | 67 | 0 | 0 | 0 | 0 | 0 |
| 16146 | 30.654 | 528.5 | 37.1 | 36.58 | 78 | 0 | 0 | 0 | 0 | 0 |
