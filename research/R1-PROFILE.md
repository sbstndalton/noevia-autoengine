# R1-PROFILE: 27B profile and flags sweep (council r1 item 2)

Worker r1-flagsweep-27b, 2026-11-14. Frozen config (state/live/frozen.json): image autoengine-llama:51da580-live,
27B UD-Q4_K_XL, -sm tensor, MTP n=2, -c 135168, GGML_SYCL_IQ4NL_NCOLS=1. Driver research/r1prof/r1prof.py,
tables research/r1prof/report.py. Raw data under ~/noevia-work/agents/r1-flagsweep-27b-runs/.

## (a) 27B per-op profile, 4K / 32K / 128K (job 0042-0533, 1-min load 1.8-2.9)

Summary, per card, per target pass (the cards run in parallel under tensor split; MTP draft passes included):

| ctx (KV len) | FA ms | FA us/call (rows3) | FA share | card decode GPU ms | ALLREDUCE ms |
|---|---|---|---|---|---|
| 4K (3840)     | 1.99  | 104  | 2.5 %  | 78.7  | 6.4 |
| 32K (32512)   | 12.25 | 637  | 13.8 % | 88.6  | 6.3 |
| 128K (129280) | 46.3  | 2408 | 37.7 % | 122.7 | 6.7 |

FA cost per call is about 18.6 us per 1K KV. Mat-vecs are flat at about 75 ms/card/pass. That sizes item 6: at 128K,
FA is the largest decode op. Prefill: ALLREDUCE is about 30 % of card-0 + exchange time per ubatch at 4K (item 5
holds), FA is 22 % of prefill at 128K, and GATED_DELTA_NET is 6-7 %.

Full tables (profiled times sync after every op: use shares and per-op ms, not the profiled t/s):


#### 27b 4k: prompt 3611 tokens (4 ubatches), prefill 13541 ms profiled / 267 t/s; decode 64 tokens in 36 target passes, 166.954 ms/pass profiled

prefill: GPU total 3241.28 ms/ubatch (summed over devices: dev0 1475.93, dev1 1125.01, dev2 640.34)

| op (prefill) | ms/ubatch | share |
|---|---|---|
| MUL_MAT q5_K | 666.762 | 20.6 % |
| ALLREDUCE | 640.343 | 19.8 % |
| MUL_MAT iq4_xs | 554.183 | 17.1 % |
| FLASH_ATTN_EXT | 412.563 | 12.7 % |
| GATED_DELTA_NET+fused3 | 217.733 | 6.7 % |
| MUL_MAT q6_K | 126.626 | 3.9 % |
| MUL_MAT q4_K | 112.272 | 3.5 % |
| ADD | 92.517 | 2.9 % |
| RMS_NORM+fused1 | 91.804 | 2.8 % |
| MUL_MAT iq4_nl | 80.892 | 2.5 % |
| MUL_MAT q8_0 | 66.641 | 2.1 % |
| GLU | 64.677 | 2.0 % |
| CONCAT | 27.410 | 0.8 % |
| SSM_CONV+fused1 | 20.516 | 0.6 % |

decode: GPU total 164.03 ms/target pass (summed over devices: dev0 78.70, dev1 78.88, dev2 6.44)

| op (decode) | ms/target pass | share |
|---|---|---|
| MUL_MAT q5_K | 30.763 | 18.8 % |
| MUL_MAT q6_K | 24.389 | 14.9 % |
| MUL_MAT+fused2 iq4_xs | 24.228 | 14.8 % |
| MUL_MAT iq4_xs | 16.019 | 9.8 % |
| MUL_MAT+fused2 q5_K | 12.292 | 7.5 % |
| MUL_MAT iq4_nl | 10.926 | 6.7 % |
| ALLREDUCE | 6.440 | 3.9 % |
| MUL_MAT q4_K | 6.419 | 3.9 % |
| RMS_NORM+fused1 | 5.632 | 3.4 % |
| FLASH_ATTN_EXT | 3.938 | 2.4 % |
| MUL_MAT q8_0 | 3.536 | 2.2 % |
| MUL_MAT+fused2 q6_K | 3.520 | 2.1 % |
| GET_ROWS | 3.408 | 2.1 % |
| ADD | 2.028 | 1.2 % |

decode FLASH_ATTN_EXT by key: FLASH_ATTN_EXT|dev0|rows3|kv3840 104 us x 595; FLASH_ATTN_EXT|dev1|rows3|kv3840 101 us x 595; FLASH_ATTN_EXT|dev0|rows1|kv3840 116 us x 70; FLASH_ATTN_EXT|dev1|rows1|kv3840 114 us x 70; FLASH_ATTN_EXT|dev1|rows4|kv3840 106 us x 17; FLASH_ATTN_EXT|dev0|rows4|kv3840 104 us x 17

#### 27b 32k: prompt 32250 tokens (32 ubatches), prefill 108569 ms profiled / 297 t/s; decode 64 tokens in 32 target passes, 186.898 ms/pass profiled

prefill: GPU total 3305.17 ms/ubatch (summed over devices: dev0 1306.95, dev1 1286.14, dev2 712.07)

| op (prefill) | ms/ubatch | share |
|---|---|---|
| ALLREDUCE | 712.075 | 21.5 % |
| MUL_MAT q5_K | 693.194 | 21.0 % |
| MUL_MAT iq4_xs | 583.553 | 17.7 % |
| FLASH_ATTN_EXT | 261.952 | 7.9 % |
| GATED_DELTA_NET+fused3 | 245.168 | 7.4 % |
| MUL_MAT q6_K | 133.080 | 4.0 % |
| MUL_MAT q4_K | 121.287 | 3.7 % |
| ADD | 110.339 | 3.3 % |
| RMS_NORM+fused1 | 104.558 | 3.2 % |
| MUL_MAT iq4_nl | 83.162 | 2.5 % |
| GLU | 72.379 | 2.2 % |
| MUL_MAT q8_0 | 69.692 | 2.1 % |
| CONCAT | 30.786 | 0.9 % |
| SSM_CONV+fused1 | 22.886 | 0.7 % |

decode: GPU total 184.31 ms/target pass (summed over devices: dev0 88.58, dev1 89.46, dev2 6.27)

| op (decode) | ms/target pass | share |
|---|---|---|
| MUL_MAT q5_K | 30.757 | 16.7 % |
| FLASH_ATTN_EXT | 24.505 | 13.3 % |
| MUL_MAT q6_K | 24.330 | 13.2 % |
| MUL_MAT+fused2 iq4_xs | 23.952 | 13.0 % |
| MUL_MAT iq4_xs | 15.991 | 8.7 % |
| MUL_MAT+fused2 q5_K | 12.268 | 6.7 % |
| MUL_MAT iq4_nl | 10.928 | 5.9 % |
| MUL_MAT q4_K | 6.403 | 3.5 % |
| ALLREDUCE | 6.266 | 3.4 % |
| RMS_NORM+fused1 | 5.609 | 3.0 % |
| MUL_MAT q8_0 | 3.528 | 1.9 % |
| GET_ROWS | 3.521 | 1.9 % |
| MUL_MAT+fused2 q6_K | 3.510 | 1.9 % |
| ADD | 2.029 | 1.1 % |

decode FLASH_ATTN_EXT by key: FLASH_ATTN_EXT|dev1|rows3|kv32512 638 us x 459; FLASH_ATTN_EXT|dev0|rows3|kv32512 638 us x 459; FLASH_ATTN_EXT|dev0|rows1|kv32512 798 us x 53; FLASH_ATTN_EXT|dev1|rows1|kv32512 796 us x 53; FLASH_ATTN_EXT|dev1|rows3|kv32256 635 us x 51; FLASH_ATTN_EXT|dev0|rows3|kv32256 630 us x 51

#### 27b 128k: prompt 129079 tokens (127 ubatches), prefill 529377 ms profiled / 244 t/s; decode 64 tokens in 29 target passes, 254.649 ms/pass profiled

prefill: GPU total 4020.45 ms/ubatch (summed over devices: dev0 1614.72, dev1 1651.53, dev2 754.20)

| op (prefill) | ms/ubatch | share |
|---|---|---|
| FLASH_ATTN_EXT | 872.994 | 21.7 % |
| ALLREDUCE | 754.199 | 18.8 % |
| MUL_MAT q5_K | 714.115 | 17.8 % |
| MUL_MAT iq4_xs | 591.503 | 14.7 % |
| GATED_DELTA_NET+fused3 | 246.400 | 6.1 % |
| MUL_MAT q6_K | 136.923 | 3.4 % |
| ADD | 126.475 | 3.1 % |
| MUL_MAT q4_K | 125.398 | 3.1 % |
| RMS_NORM+fused1 | 108.306 | 2.7 % |
| MUL_MAT iq4_nl | 83.899 | 2.1 % |
| GLU | 73.291 | 1.8 % |
| MUL_MAT q8_0 | 70.591 | 1.8 % |
| CONCAT | 31.348 | 0.8 % |
| SSM_CONV+fused1 | 23.212 | 0.6 % |

decode: GPU total 253.85 ms/target pass (summed over devices: dev0 122.71, dev1 124.49, dev2 6.65)

| op (decode) | ms/target pass | share |
|---|---|---|
| FLASH_ATTN_EXT | 93.359 | 36.8 % |
| MUL_MAT q5_K | 30.876 | 12.2 % |
| MUL_MAT q6_K | 24.364 | 9.6 % |
| MUL_MAT+fused2 iq4_xs | 24.074 | 9.5 % |
| MUL_MAT iq4_xs | 15.999 | 6.3 % |
| MUL_MAT+fused2 q5_K | 12.315 | 4.9 % |
| MUL_MAT iq4_nl | 10.867 | 4.3 % |
| ALLREDUCE | 6.655 | 2.6 % |
| MUL_MAT q4_K | 6.426 | 2.5 % |
| RMS_NORM+fused1 | 5.602 | 2.2 % |
| MUL_MAT q8_0 | 3.529 | 1.4 % |
| GET_ROWS | 3.523 | 1.4 % |
| MUL_MAT+fused2 q6_K | 3.511 | 1.4 % |
| ADD | 2.038 | 0.8 % |

decode FLASH_ATTN_EXT by key: FLASH_ATTN_EXT|dev1|rows3|kv129280 2453 us x 459; FLASH_ATTN_EXT|dev0|rows3|kv129280 2408 us x 459; FLASH_ATTN_EXT|dev1|rows1|kv129280 3065 us x 56; FLASH_ATTN_EXT|dev0|rows1|kv129280 3053 us x 56; FLASH_ATTN_EXT|dev1|rows4|kv129280 2442 us x 17; FLASH_ATTN_EXT|dev0|rows4|kv129280 2432 us x 17


## Flash-Next per-op profile, 4K / 64K (job 0042-0611, quiet start: P-core busy 0.92, 1-min load 3.3-4.5)

Frozen Flash-Next config (51da580-live, ncm 42, -ts 26,22, MTP n=2), GGML_SYCL_OP_PROFILE=1 (syncs after every op, so use
shares and per-op ms, not profiled t/s). GPU ops only: the 42 CPU expert layers do not appear.

| ctx | FA ms/pass (decode) | MUL_MAT_ID ms/pass (decode, GPU) | GPU decode ms/pass (both cards) | FA ms/ubatch (prefill) | MUL_MAT_ID ms/ubatch (prefill, GPU) | GPU prefill ms/ubatch |
|---|---|---|---|---|---|---|
| 4K  | 2.63  | 5.90 | 92.35  | 334.1 | 782.4 | 2301.6 |
| 64K | 29.97 | 5.71 | 125.98 | 379.9 | 886.5 | 2929.0 |

For item 7 (sparse FA): decode FA grows 2.6 -> 30.0 ms/pass from 4K to 64K (24 % of GPU decode time at 64K, about
2.2 ms per 3-row call per card at kv 62720). For item 10: prefill GPU MUL_MAT_ID (the GPU expert layers) is 34 % of
GPU prefill per ubatch at 4K and 30 % at 64K; at 64K the LIGHTNING_INDEXER (433 ms/ubatch) passes FA (380 ms).

#### flashnext 4k: prompt 3611 tokens (4 ubatches), prefill 23225 ms profiled / 155 t/s; decode 64 tokens in 36 target passes, 173.486 ms/pass profiled

prefill: GPU total 2301.56 ms/ubatch (summed over devices: dev0 1657.55, dev1 644.02)

| op (prefill) | ms/ubatch | share |
|---|---|---|
| FLASH_ATTN_EXT | 334.144 | 14.5 % |
| MUL_MAT_ID q2_0 | 198.144 | 8.6 % |
| MUL_MAT bf16 | 193.424 | 8.4 % |
| GATED_DELTA_NET+fused3 | 172.233 | 7.5 % |
| MUL_MAT_ID iq3_s | 124.108 | 5.4 % |
| MUL_MAT_ID iq2_xs | 123.077 | 5.3 % |
| MUL_MAT_ID iq2_s | 115.369 | 5.0 % |
| MUL_MAT_ID iq2_xxs | 104.891 | 4.6 % |
| MUL_MAT q6_K | 92.123 | 4.0 % |
| RMS_NORM+fused1 | 89.467 | 3.9 % |
| MUL_MAT iq4_xs | 75.249 | 3.3 % |
| DSV4_HC_POST | 73.387 | 3.2 % |
| MUL_MAT q4_K | 59.813 | 2.6 % |
| MUL_MAT_ID iq4_nl | 56.975 | 2.5 % |

decode: GPU total 92.35 ms/target pass (summed over devices: dev0 41.92, dev1 50.43)

| op (decode) | ms/target pass | share |
|---|---|---|
| MUL_MAT bf16 | 23.965 | 25.9 % |
| MUL_MAT q6_K | 10.954 | 11.9 % |
| MUL_MAT iq4_xs | 5.107 | 5.5 % |
| GET_ROWS | 3.869 | 4.2 % |
| MUL_MAT q4_K | 3.230 | 3.5 % |
| MUL_MAT q5_K | 3.212 | 3.5 % |
| RMS_NORM+fused1 | 3.178 | 3.4 % |
| SCALE | 2.784 | 3.0 % |
| FLASH_ATTN_EXT | 2.634 | 2.9 % |
| MUL_MAT iq3_s | 2.197 | 2.4 % |
| MUL | 2.162 | 2.3 % |
| UNARY | 1.898 | 2.1 % |
| SET_ROWS | 1.752 | 1.9 % |
| ADD+fused1 | 1.727 | 1.9 % |

decode FLASH_ATTN_EXT by key: FLASH_ATTN_EXT|dev1|rows3|kv3840 193 us x 238; FLASH_ATTN_EXT|dev0|rows3|kv3840 192 us x 204; FLASH_ATTN_EXT|dev1|rows1|kv3840 89 us x 75; FLASH_ATTN_EXT|dev1|rows4|kv3840 217 us x 7; FLASH_ATTN_EXT|dev0|rows4|kv3840 174 us x 6; FLASH_ATTN_EXT|dev0|rows1|kv3840 91 us x 6

#### flashnext 64k: prompt 62568 tokens (62 ubatches), prefill 297086 ms profiled / 211 t/s; decode 64 tokens in 24 target passes, 196.922 ms/pass profiled

prefill: GPU total 2928.99 ms/ubatch (summed over devices: dev0 1880.61, dev1 1048.38)

| op (prefill) | ms/ubatch | share |
|---|---|---|
| LIGHTNING_INDEXER | 432.694 | 14.8 % |
| FLASH_ATTN_EXT | 379.934 | 13.0 % |
| MUL_MAT_ID q2_0 | 214.332 | 7.3 % |
| GATED_DELTA_NET+fused3 | 192.851 | 6.6 % |
| MUL_MAT bf16 | 173.252 | 5.9 % |
| MUL_MAT_ID iq3_s | 142.039 | 4.8 % |
| MUL_MAT_ID iq2_xs | 141.248 | 4.8 % |
| MUL_MAT_ID iq2_s | 132.145 | 4.5 % |
| MUL_MAT_ID iq2_xxs | 126.276 | 4.3 % |
| RMS_NORM+fused1 | 98.125 | 3.4 % |
| MUL_MAT q6_K | 81.412 | 2.8 % |
| DSV4_HC_POST | 80.366 | 2.7 % |
| MUL_MAT iq4_xs | 70.340 | 2.4 % |
| MUL_MAT_ID iq4_nl | 64.076 | 2.2 % |

decode: GPU total 125.98 ms/target pass (summed over devices: dev0 56.85, dev1 69.13)

| op (decode) | ms/target pass | share |
|---|---|---|
| FLASH_ATTN_EXT | 29.974 | 23.8 % |
| MUL_MAT bf16 | 23.919 | 19.0 % |
| MUL_MAT q6_K | 11.158 | 8.9 % |
| GET_ROWS | 6.014 | 4.8 % |
| MUL_MAT iq4_xs | 5.247 | 4.2 % |
| MUL_MAT q4_K | 3.402 | 2.7 % |
| MUL_MAT q5_K | 3.207 | 2.5 % |
| LIGHTNING_INDEXER | 3.135 | 2.5 % |
| RMS_NORM+fused1 | 3.106 | 2.5 % |
| SCALE | 2.719 | 2.2 % |
| MUL | 2.319 | 1.8 % |
| MUL_MAT iq3_s | 2.218 | 1.8 % |
| UNARY | 1.849 | 1.5 % |
| SET_ROWS | 1.762 | 1.4 % |

decode FLASH_ATTN_EXT by key: FLASH_ATTN_EXT|dev1|rows3|kv62720 2192 us x 154; FLASH_ATTN_EXT|dev0|rows3|kv62720 2254 us x 132; FLASH_ATTN_EXT|dev1|rows1|kv62720 759 us x 46; FLASH_ATTN_EXT|dev1|rows4|kv62720 2475 us x 7; FLASH_ATTN_EXT|dev0|rows4|kv62720 2497 us x 6; FLASH_ATTN_EXT|dev1|rows2|kv62720 1296 us x 7

