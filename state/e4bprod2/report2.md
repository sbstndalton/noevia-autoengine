| arm vs ref | top-1 | KL mean | identical | clear-winner div | max dlogprob | smoke cand vs ref |
|---|---|---|---|---|---|---|
| A24 vs C | 0.9970 | 0.00028 | 17/24 | 0 | 3.938 | 7 vs 7 |
| Akv16q vs C | 0.9964 | 0.00026 | 16/24 | 2 | 3.861 | 7 vs 7 |
| Bkv24 vs C | 0.9919 | 0.00110 | 10/24 | 6 | 3.540 | 7 vs 7 |
| Bkv16 vs C | 0.9925 | 0.00135 | 9/24 | 4 | 3.338 | 7 vs 7 |
| Akv16q vs A24 | 0.9978 | 0.00005 | 18/24 | 0 | 0.918 | 7 vs 7 |
| Bkv24 vs A24 | 0.9933 | 0.00109 | 11/24 | 5 | 3.119 | 7 vs 7 |
| Bkv16 vs A24 | 0.9926 | 0.00096 | 10/24 | 5 | 4.123 | 7 vs 7 |
| Akv16q vs C LONG 3x512 | 0.9928 | 0.00052 | 0/3 | 1 | 3.158 | mean prefix 139 |
| Bkv24 vs C LONG 3x512 | 0.9889 | 0.00106 | 0/3 | 2 | 3.495 | mean prefix 89 |
| Bkv16 vs C LONG 3x512 | 0.9799 | 0.00094 | 0/3 | 1 | 3.231 | mean prefix 49 |

Akv16q needles @14000: [True, True, True] (12440 tok, 147.4 s)

Bkv24 needles @14000: [True, True, True] (12440 tok, 7.3 s)

Bkv24 needles @30000: [True, True, True] (26577 tok, 11.0 s)

Bkv16 needles @14000: [True, True, True] (12440 tok, 5.7 s)

Bkv16 needles @30000: [True, True, True] (26577 tok, 10.7 s)

Bkv16 quick speed: decode short 52.319, @4K decode 49.96143173397321 prefill 1342.208343605336

Asec quick speed: decode short 26.341, @4K decode 11.859761253239109 prefill 217.70130011734767

Asec spawn args (P1 scoping): no-kv-offload flags = ['--no-kv-offload']
