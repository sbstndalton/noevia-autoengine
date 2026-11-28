2026-11-11T01:54:07Z
img=dfd8e9bfdc67 env=[] dev=01 model=gemma4-26b-qat/gemma-4-26B_q4_0-it.gguf args=-ngl 99 -fa 1 -ub 1024 -p 1024 -n 64 -d 0,8192 -r 2 -sm layer
|  |                   |                                       |       |Max    |        |Max  |Global |                     |
|  |                   |                                       |       |compute|Max work|sub  |mem    |                     |
| 0| [level_zero:gpu:0]|             Intel Arc Pro B50 Graphics|   20.1|    128|    1024|   32| 17095M|         1.15.38308+1|
| 1| [level_zero:gpu:1]|             Intel Arc Pro B50 Graphics|   20.1|    128|    1024|   32| 17095M|         1.15.38308+1|
| 0| [level_zero:gpu:0]|      Y|
| 1| [level_zero:gpu:1]|      Y|
| model                          |       size |     params | backend    | ngl | n_ubatch |  fa |            test |                  t/s |
| gemma4 26B.A4B Q4_0            |  13.43 GiB |    25.23 B | SYCL       |  99 |     1024 |   1 |          pp1024 |      1112.23 ± 17.30 |
| gemma4 26B.A4B Q4_0            |  13.43 GiB |    25.23 B | SYCL       |  99 |     1024 |   1 |            tg64 |         33.18 ± 0.00 |
| gemma4 26B.A4B Q4_0            |  13.43 GiB |    25.23 B | SYCL       |  99 |     1024 |   1 |  pp1024 @ d8192 |       1063.01 ± 0.76 |
| gemma4 26B.A4B Q4_0            |  13.43 GiB |    25.23 B | SYCL       |  99 |     1024 |   1 |    tg64 @ d8192 |         29.97 ± 0.07 |
2026-11-11T01:55:34Z
