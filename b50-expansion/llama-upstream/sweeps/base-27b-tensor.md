2026-11-11T10:38:27Z
img=dfd8e9bfdc67 env=[-e GGML_SYCL_DEV2DEV_MEMCPY=2] dev=01 model=hf-downloads/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf args=-ngl 99 -fa 1 -ub 1024 -p 1024 -n 64 -d 0,8192 -r 2 -sm tensor
|  |                   |                                       |       |Max    |        |Max  |Global |                     |
|  |                   |                                       |       |compute|Max work|sub  |mem    |                     |
| 0| [level_zero:gpu:0]|             Intel Arc Pro B50 Graphics|   20.1|    128|    1024|   32| 17095M|         1.15.38308+1|
| 1| [level_zero:gpu:1]|             Intel Arc Pro B50 Graphics|   20.1|    128|    1024|   32| 17095M|         1.15.38308+1|
| 0| [level_zero:gpu:0]|      Y|
| 1| [level_zero:gpu:1]|      Y|
| model                          |       size |     params | backend    | ngl | n_ubatch |     sm |  fa |            test |                  t/s |
| qwen35 27B Q4_K - Medium       |  16.34 GiB |    27.32 B | SYCL       |  99 |     1024 | tensor |   1 |          pp1024 |        557.60 ± 0.44 |
| qwen35 27B Q4_K - Medium       |  16.34 GiB |    27.32 B | SYCL       |  99 |     1024 | tensor |   1 |            tg64 |         15.34 ± 0.03 |
| qwen35 27B Q4_K - Medium       |  16.34 GiB |    27.32 B | SYCL       |  99 |     1024 | tensor |   1 |  pp1024 @ d8192 |        511.66 ± 1.81 |
| qwen35 27B Q4_K - Medium       |  16.34 GiB |    27.32 B | SYCL       |  99 |     1024 | tensor |   1 |    tg64 @ d8192 |         14.46 ± 0.06 |
2026-11-11T10:40:22Z
