2026-11-11T01:47:50Z
img=dfd8e9bfdc67 env=[-e GGML_SYCL_DEV2DEV_MEMCPY=2] dev=01 model=qwen36/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf args=-ngl 99 -fa 1 -ub 1024 -p 1024 -n 64 -d 0,8192 -r 2 -sm tensor
|  |                   |                                       |       |Max    |        |Max  |Global |                     |
|  |                   |                                       |       |compute|Max work|sub  |mem    |                     |
| 0| [level_zero:gpu:0]|             Intel Arc Pro B50 Graphics|   20.1|    128|    1024|   32| 17095M|         1.15.38308+1|
| 1| [level_zero:gpu:1]|             Intel Arc Pro B50 Graphics|   20.1|    128|    1024|   32| 17095M|         1.15.38308+1|
| 0| [level_zero:gpu:0]|      Y|
| 1| [level_zero:gpu:1]|      Y|
| model                          |       size |     params | backend    | ngl | n_ubatch |     sm |  fa |            test |                  t/s |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 | tensor |   1 |          pp1024 |        926.23 ± 4.65 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 | tensor |   1 |            tg64 |         47.51 ± 0.29 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 | tensor |   1 |  pp1024 @ d8192 |       888.99 ± 11.72 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 | tensor |   1 |    tg64 @ d8192 |         46.49 ± 0.05 |
2026-11-11T01:51:19Z
