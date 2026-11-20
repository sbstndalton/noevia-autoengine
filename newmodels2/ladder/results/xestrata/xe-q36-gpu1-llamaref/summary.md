# Timing: xe-q36-gpu1-llamaref

kind=llama img=autoengine-llama:5f60181-master devs=1 cfg= gguf=models/qwen36/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf ctx=32768 envx=[] llama_args=[--n-gpu-layers auto --fit on -b 2048 -ctk f16 -ctv f16 --cache-ram 0] stage 1 reference, GPU1 + RAM

Cold requests, medians of 3 runs, max_tokens 2048, temperature 0, thinking off. First answer = first visible token (client clock). Prefill and decode = the server's own timings.

| prompt tokens | first answer s | prefill t/s | decode t/s | decode t/s (client clock) | answer tokens | cache_n | drafts offered | drafts kept | capped | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| 996 | 2.033 | 497.542 | 39.078 | 39.08 | 79 | 0 | None | None | 0 | 0 |
| 4557 | 7.615 | 599.377 | 38.029 | 38.03 | 82 | 0 | None | None | 0 | 0 |
| 16146 | 25.589 | 631.675 | 35.954 | 35.95 | 88 | 0 | None | None | 0 | 0 |
