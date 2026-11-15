# fnsweep s2 (baseline off)

- off r1: err none; tg - @4K - pp - pp16k - vram [4.22, 13.0] acc - smoke None load 4.5 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
    needle 63000: recall 1.00 missed []; prefill 63024 tok 411138 ms; tg 13.41 acc 278/464
- off r2: err none; tg - @4K - pp - pp16k - vram [4.22, 13.0] acc - smoke None load 4.3 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
    needle 63000: recall 1.00 missed []; prefill 63024 tok 423968 ms; tg 12.41 acc 262/495
- fa1 r1: err none; tg - @4K - pp - pp16k - vram [4.22, 13.0] acc - smoke None load 4.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
    needle 63000: recall 1.00 missed []; prefill 63024 tok 421315 ms; tg 12.44 acc 279/464
- fa1 r2: err none; tg - @4K - pp - pp16k - vram [4.22, 13.0] acc - smoke None load 5.5 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
    needle 63000: recall 1.00 missed []; prefill 63024 tok 423227 ms; tg 13.29 acc 281/459
- mr4 r1: err none; tg - @4K - pp - pp16k - vram [4.22, 13.0] acc - smoke None load 5.1 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
    needle 63000: recall 1.00 missed []; prefill 63024 tok 410535 ms; tg 16.26 acc 278/465
- mr4 r2: err none; tg - @4K - pp - pp16k - vram [4.22, 13.0] acc - smoke None load 5.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
    needle 63000: recall 1.00 missed []; prefill 63024 tok 381527 ms; tg 15.86 acc 275/470
  fa1 needle 63000 r1 vs base: tg -7.2%, story identical prefix 534/2330 chars
  fa1 needle 63000 r2 vs base: tg +7.1%, story identical prefix 155/2321 chars
  mr4 needle 63000 r1 vs base: tg +30.7%, story identical prefix 206/2263 chars
  mr4 needle 63000 r2 vs base: tg +19.3%, story identical prefix 117/2234 chars
