| arm | image | KV | overrides | cold 1st req s | TTFT 32 / 128 / 1K s | cached 1K s | decode short | @4K decode | @4K prefill | @4K TTFT s | @16K prefill / decode | smoke |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | b11610-n5 | CPU |  | 13.02 | 0.222 / 0.297 / 1.512 | 0.057 | 30.563 | 12.566 | 264.45 | 13.434 | 76.5676326981329 / 6.658855357444996 | 7 |
| Akv | b11610-n5 | GPU |  | 9.6 | 0.204 / 0.287 / 1.511 | 0.044 | 41.551 | 29.936 | 265.716 | 13.379 | 76.8199254774277 / 18.432090879786916 | 7 |
| B | 5f60181-master | CPU |  | 3.95 | 0.138 / 0.175 / 1.036 | 0.052 | 41.344 | 19.716 | 1864.424 | 2.368 | 2662.7530634971163 / 11.900069029770505 | 7 |
| Bkv | 5f60181-master | GPU |  | 3.16 | 0.122 / 0.148 / 0.808 | 0.035 | 51.556 | 49.093 | 2110.75 | 2.141 | 3012.193585178888 / 45.78908107082994 | 7 |
| Akv16 | b11610-n5 | GPU | {'cache-type-k': 'f16', 'cache-type-v': 'f16'} | 10.7 | 0.197 / 0.288 / 1.501 | 0.047 | 45.13 | 40.349 | 265.772 | 13.394 | 76.4407089860311 / 35.41523808939532 | 7 |
| Akvub | b11610-n5 | GPU | {'ubatch-size': '2048', 'batch-size': '2048'} | 10.51 | 0.207 / 0.3 / 1.527 | 0.047 | 41.741 | 28.987 | 264.595 | 13.435 | None / None | None |
| A2 | b11610-n5 | CPU |  | 9.82 | 0.224 / 0.31 / 1.561 | 0.054 | 30.258 | 12.699 | 260.962 | 13.613 | 76.2947875436855 / 6.684310790977654 | 7 |

| quality | top-1 | KL mean | identical | clear-winner div | smoke | pass |
|---|---|---|---|---|---|---|
| A2 vs A | 1.0 | 0.00000 | 8/8 | 0 | 7 vs 7 | True |
| Akv vs A | 0.9989 | 0.00003 | 7/8 | 0 | 7 vs 7 | True |
| Akv16 vs A | 0.9977 | 0.00005 | 6/8 | 0 | 7 vs 7 | True |
| B vs A | 0.9959 | 0.00109 | 5/8 | 2 | 7 vs 7 | False |
| Bkv vs A | 0.9959 | 0.00109 | 5/8 | 2 | 7 vs 7 | False |
| Bkv vs Akv | 0.9959 | 0.00112 | 5/8 | 2 | 7 vs 7 | False |
| Bkv vs B | 1.0 | 0.00000 | 8/8 | 0 | 7 vs 7 | True |

A KV/offload log lines: 

Akv KV/offload log lines: 

B KV/offload log lines: 

Bkv KV/offload log lines: 

Akv16 KV/offload log lines: 

Akvub KV/offload log lines: 

A2 KV/offload log lines: 
