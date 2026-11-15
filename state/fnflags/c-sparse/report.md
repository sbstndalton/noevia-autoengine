# fnsweep c-sparse (baseline long-off)

- long-off r1: err none; tg - @4K - pp - pp16k - vram [4.22, 13.01] acc - smoke None load 5.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
    long 32000: prompt 32000 tok 134579 ms, tg 14.01, acc 33/57
    long 63000: prompt 63000 tok 292689 ms, tg 13.53, acc 38/49
- long-sparse r1: err none; tg - @4K - pp - pp16k - vram [4.22, 13.01] acc - smoke None load 3.2 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 117, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
    long 32000: prompt 32000 tok 135427 ms, tg 16.91, acc 37/52
    long 63000: prompt 63000 tok 283697 ms, tg 13.98, acc 36/52
  long-sparse long 32000 r1 vs base: same top-1 16/64, identical prefix 9
  long-sparse long 63000 r1 vs base: same top-1 63/64, identical prefix 4
