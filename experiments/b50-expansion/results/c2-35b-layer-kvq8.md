2026-11-11T01:55:34Z
img=dfd8e9bfdc67 env=[] dev=01 model=qwen36/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf args=-ngl 99 -fa 1 -ub 1024 -p 1024 -n 64 -d 0,8192 -r 2 -sm layer -ctk q8_0 -ctv q8_0
|  |                   |                                       |       |Max    |        |Max  |Global |                     |
|  |                   |                                       |       |compute|Max work|sub  |mem    |                     |
| 0| [level_zero:gpu:0]|             Intel Arc Pro B50 Graphics|   20.1|    128|    1024|   32| 17095M|         1.15.38308+1|
| 1| [level_zero:gpu:1]|             Intel Arc Pro B50 Graphics|   20.1|    128|    1024|   32| 17095M|         1.15.38308+1|
| 0| [level_zero:gpu:0]|      Y|
| 1| [level_zero:gpu:1]|      Y|
| model                          |       size |     params | backend    | ngl | n_ubatch | type_k | type_v |  fa |            test |                  t/s |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   q8_0 |   q8_0 |   1 |          pp1024 |       968.47 ± 31.11 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   q8_0 |   q8_0 |   1 |            tg64 |         44.44 ± 0.12 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   q8_0 |   q8_0 |   1 |  pp1024 @ d8192 |        936.72 ± 4.10 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   q8_0 |   q8_0 |   1 |    tg64 @ d8192 |         39.20 ± 0.03 |
2026-11-11T01:58:31Z
