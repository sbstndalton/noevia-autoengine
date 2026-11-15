# fnsweep s1 (baseline off)

- off r1: err none; tg 18.07 @4K 17.35 pp 224.0 pp16k - vram [4.22, 13.01] acc 0.628 smoke 8 load 2.4 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
    needle 32000: recall 1.00 missed []; prefill 32007 tok 186484 ms; tg 13.78 acc 271/480
- mr4 r1: err none; tg 18.48 @4K 17.37 pp 225.8 pp16k - vram [4.22, 13.01] acc 0.627 smoke 8 load 5.0 cache_unstable True swap 0.4 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0} | G2 vs base: top1 0.991 kl 0.0007; 32-120 tok (18): top1 0.992 kl 0.0003
    needle 32000: recall 1.00 missed []; prefill 32007 tok 183084 ms; tg 17.43 acc 281/459
  mr4 tg_4k vs base per round: +0.1%
  mr4 tg vs base per round: +2.3%
  mr4 pp vs base per round: +0.8%
  mr4 draft_acceptance vs base per round: -0.002
  mr4 needle 32000 r1 vs base: tg +26.5%, story identical prefix 117/2314 chars
