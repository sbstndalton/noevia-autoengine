2026-11-11T01:51:19Z
img=dfd8e9bfdc67 env=[-e GGML_SYCL_DEV2DEV_MEMCPY=2] dev=01 model=gemma4-26b-qat/gemma-4-26B_q4_0-it.gguf args=-ngl 99 -fa 1 -ub 1024 -p 1024 -n 64 -d 0,8192 -r 2 -sm tensor
|  |                   |                                       |       |Max    |        |Max  |Global |                     |
|  |                   |                                       |       |compute|Max work|sub  |mem    |                     |
| 0| [level_zero:gpu:0]|             Intel Arc Pro B50 Graphics|   20.1|    128|    1024|   32| 17095M|         1.15.38308+1|
| 1| [level_zero:gpu:1]|             Intel Arc Pro B50 Graphics|   20.1|    128|    1024|   32| 17095M|         1.15.38308+1|
| 0| [level_zero:gpu:0]|      Y|
| 1| [level_zero:gpu:1]|      Y|
| model                          |       size |     params | backend    | ngl | n_ubatch |     sm |  fa |            test |                  t/s |
| gemma4 26B.A4B Q4_0            |  13.43 GiB |    25.23 B | SYCL       |  99 |     1024 | tensor |   1 |          pp1024 |        789.16 ± 6.68 |
| gemma4 26B.A4B Q4_0            |  13.43 GiB |    25.23 B | SYCL       |  99 |     1024 | tensor |   1 |            tg64 |         37.30 ± 0.07 |
| gemma4 26B.A4B Q4_0            |  13.43 GiB |    25.23 B | SYCL       |  99 |     1024 | tensor |   1 |  pp1024 @ d8192 |        763.77 ± 1.07 |
| gemma4 26B.A4B Q4_0            |  13.43 GiB |    25.23 B | SYCL       |  99 |     1024 | tensor |   1 |    tg64 @ d8192 |         34.93 ± 0.38 |
2026-11-11T01:54:07Z
