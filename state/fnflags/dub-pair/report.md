# fnsweep dub-pair (baseline frozen)

A/A (baseline r1 vs r2) G2: top1 0.991 kl 0.0007 exact 18/24
- frozen r1: err none; tg 11.92 @4K 13.74 pp 193.3 pp16k - vram [4.22, 13.01] acc 0.585 smoke 8 load 8.8 noise 0.64 cache_unstable True swap 0.2 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
- frozen r2: err none; tg 18.50 @4K 18.53 pp 241.4 pp16k - vram [4.22, 13.01] acc 0.624 smoke 8 load 5.0 noise 0.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
- dub256 r1: err none; tg 17.67 @4K 16.55 pp 217.6 pp16k - vram [4.22, 12.34] acc 0.595 smoke 8 load 7.6 noise 0.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0} | G2 vs base: top1 0.991 kl 0.0007; 32-120 tok (18): top1 0.992 kl 0.0004
- dub256 r2: err none; tg 17.52 @4K 18.80 pp 230.4 pp16k - vram [4.22, 12.34] acc 0.592 smoke 8 load 5.8 noise 0.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0} | G2 vs base: top1 0.994 kl 0.0007; 32-120 tok (18): top1 0.994 kl 0.0004
  dub256 tg_4k vs base per round: +20.4%, +1.4%
  dub256 tg vs base per round: +48.2%, -5.3%
  dub256 pp vs base per round: +12.6%, -4.5%
  dub256 draft_acceptance vs base per round: +0.009, -0.032
