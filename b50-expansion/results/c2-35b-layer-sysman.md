2026-11-11T01:58:31Z
img=dfd8e9bfdc67 env=[-e ZES_ENABLE_SYSMAN=1] dev=01 model=qwen36/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf args=-ngl 99 -fa 1 -ub 1024 -p 1024 -n 64 -d 0,8192 -r 2 -sm layer
|  |                   |                                       |       |Max    |        |Max  |Global |                     |
|  |                   |                                       |       |compute|Max work|sub  |mem    |                     |
| 0| [level_zero:gpu:0]|             Intel Arc Pro B50 Graphics|   20.1|    128|    1024|   32| 17095M|         1.15.38308+1|
| 1| [level_zero:gpu:1]|             Intel Arc Pro B50 Graphics|   20.1|    128|    1024|   32| 17095M|         1.15.38308+1|
| 0| [level_zero:gpu:0]|      Y|
| 1| [level_zero:gpu:1]|      Y|
| model                          |       size |     params | backend    | ngl | n_ubatch |  fa |            test |                  t/s |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   1 |          pp1024 |       943.18 ± 15.23 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   1 |            tg64 |         44.73 ± 0.18 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   1 |  pp1024 @ d8192 |       929.78 ± 22.11 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   1 |    tg64 @ d8192 |         42.29 ± 0.03 |
2026-11-11T02:03:25Z
