2026-11-11T01:43:03Z
img=dfd8e9bfdc67 env=[] dev=01 model=qwen36/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf args=-ngl 99 -sm layer -fa 0,1 -ub 256,512,1024,2048 -p 1024 -n 64 -d 0,8192 -r 2
|  |                   |                                       |       |Max    |        |Max  |Global |                     |
|  |                   |                                       |       |compute|Max work|sub  |mem    |                     |
| 0| [level_zero:gpu:0]|             Intel Arc Pro B50 Graphics|   20.1|    128|    1024|   32| 17095M|         1.15.38308+1|
| 1| [level_zero:gpu:1]|             Intel Arc Pro B50 Graphics|   20.1|    128|    1024|   32| 17095M|         1.15.38308+1|
| 0| [level_zero:gpu:0]|      Y|
| 1| [level_zero:gpu:1]|      Y|
| model                          |       size |     params | backend    | ngl | n_ubatch |  fa |            test |                  t/s |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |      256 |   0 |          pp1024 |        706.98 ± 7.60 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |      256 |   0 |            tg64 |         44.75 ± 0.11 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |      256 |   0 |  pp1024 @ d8192 |        614.08 ± 0.07 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |      256 |   0 |    tg64 @ d8192 |         36.89 ± 0.05 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |      256 |   1 |          pp1024 |       711.35 ± 10.22 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |      256 |   1 |            tg64 |         44.80 ± 0.28 |
state_seq_set_data: error loading state: failed to restore kv cache
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |      256 |   1 |  pp1024 @ d8192 |        673.03 ± 1.29 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |      256 |   1 |    tg64 @ d8192 |         42.73 ± 0.18 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |      512 |   0 |          pp1024 |        854.90 ± 6.49 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |      512 |   0 |            tg64 |         44.85 ± 0.05 |
state_seq_set_data: error loading state: failed to restore kv cache
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |      512 |   0 |  pp1024 @ d8192 |        732.48 ± 7.42 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |      512 |   0 |    tg64 @ d8192 |         36.88 ± 0.05 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |      512 |   1 |          pp1024 |        865.13 ± 3.65 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |      512 |   1 |            tg64 |         44.66 ± 0.09 |
state_seq_set_data: error loading state: failed to restore kv cache
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |      512 |   1 |  pp1024 @ d8192 |        831.96 ± 2.30 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |      512 |   1 |    tg64 @ d8192 |         42.13 ± 0.02 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   0 |          pp1024 |       944.13 ± 26.72 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   0 |            tg64 |         44.26 ± 0.03 |
state_seq_set_data: error loading state: failed to restore kv cache
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   0 |  pp1024 @ d8192 |       787.05 ± 13.84 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   0 |    tg64 @ d8192 |         36.44 ± 0.08 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   1 |          pp1024 |       967.90 ± 24.07 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   1 |            tg64 |         44.29 ± 0.04 |
state_seq_set_data: error loading state: failed to restore kv cache
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   1 |  pp1024 @ d8192 |        925.25 ± 1.16 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     1024 |   1 |    tg64 @ d8192 |         42.12 ± 0.02 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     2048 |   0 |          pp1024 |       927.46 ± 27.97 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     2048 |   0 |            tg64 |         44.26 ± 0.00 |
state_seq_set_data: error loading state: failed to restore kv cache
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     2048 |   0 |  pp1024 @ d8192 |       786.54 ± 14.94 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     2048 |   0 |    tg64 @ d8192 |         36.59 ± 0.16 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     2048 |   1 |          pp1024 |       960.97 ± 21.98 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     2048 |   1 |            tg64 |         44.44 ± 0.11 |
state_seq_set_data: error loading state: failed to restore kv cache
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     2048 |   1 |  pp1024 @ d8192 |       925.55 ± 13.21 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | SYCL       |  99 |     2048 |   1 |    tg64 @ d8192 |         41.91 ± 0.00 |
2026-11-11T01:47:00Z
