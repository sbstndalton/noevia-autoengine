2026-11-11T10:52:47Z
img=llama-sycl:459ab1cd-combo-b50 env=[] dev=01 model=qwen36/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf args=-ngl 99 -fa 1 -ub 1024 -p 1024 -n 64 -d 0,8192 -r 2 -sm layer
|  |                   |                                       |       |Max    |        |Max  |Global |                     |
|  |                   |                                       |       |compute|Max work|sub  |mem    |                     |
| 0| [level_zero:gpu:0]|             Intel Arc Pro B50 Graphics|   20.1|    128|    1024|   32| 17095M|         1.15.38308+1|
| 1| [level_zero:gpu:1]|             Intel Arc Pro B50 Graphics|   20.1|    128|    1024|   32| 17095M|         1.15.38308+1|
| 0| [level_zero:gpu:0]|      Y|
| 1| [level_zero:gpu:1]|      Y|
| model                          |       size |     params | backend    | ngl | n_ubatch |  fa |            test |                  t/s |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   1 |          pp1024 |       1474.12 ± 0.43 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   1 |            tg64 |         44.96 ± 0.00 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   1 |  pp1024 @ d8192 |      1364.14 ± 22.06 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   1 |    tg64 @ d8192 |         42.43 ± 0.02 |
2026-11-11T10:53:10Z
