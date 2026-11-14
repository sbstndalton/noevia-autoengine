# fnsweep s0 (baseline off)

- off r1: err none; tg 16.39 @4K 18.03 pp 216.3 pp16k - vram [4.22, 13.01] acc 0.607 smoke 8 load 12.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
    needle 32000: recall 1.00 missed []; prefill 32007 tok 206621 ms; tg 12.48 acc 104/171
    needle 63000: recall 1.00 missed []; prefill 64224 tok 427172 ms; tg 11.08 acc 102/177
  NOISY - off r2: err none; tg - @4K - pp - pp16k - vram [4.22, 13.0] acc - smoke None load 6.5 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
    needle 32000: recall 1.00 missed []; prefill 32007 tok 240048 ms; tg 15.07 acc 108/165
    needle 63000: recall 1.00 missed []; prefill 64224 tok 430180 ms; tg 9.41 acc 102/177
- on r1: err none; tg 11.63 @4K 11.06 pp 193.3 pp16k - vram [4.22, 13.01] acc 0.595 smoke 8 load 18.2 cache_unstable True swap 0.1 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0} | G2 vs base: top1 0.991 kl 0.0007; 32-120 tok (18): top1 0.994 kl 0.0004
    needle 32000: recall 1.00 missed []; prefill 32007 tok 197975 ms; tg 14.65 acc 101/179
    needle 63000: recall 1.00 missed []; prefill 64224 tok 403959 ms; tg 12.61 acc 99/182
- on r2: err none; tg - @4K - pp - pp16k - vram [4.22, 13.0] acc - smoke None load 12.4 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
    needle 32000: recall 1.00 missed []; prefill 32007 tok 238382 ms; tg 9.77 acc 95/190
    needle 63000: recall 1.00 missed []; prefill 64224 tok 405532 ms; tg 13.17 acc 103/174
  on tg_4k vs base per round: -38.7%
  on tg vs base per round: -29.1%
  on pp vs base per round: -10.6%
  on draft_acceptance vs base per round: -0.012
  on needle 32000 r1 vs base: tg +17.4%, story identical prefix 155/860 chars
  on needle 63000 r1 vs base: tg +13.7%, story identical prefix 155/890 chars
  on needle 32000 r2 vs base: tg -35.2%, story identical prefix 117/826 chars
  on needle 63000 r2 vs base: tg +40.0%, story identical prefix 117/825 chars
