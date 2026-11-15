# fnsweep r3-layout (baseline frozen)

A/A (baseline r1 vs r2) G2: top1 0.991 kl 0.0007 exact 18/24
- frozen r1: err none; tg 17.28 @4K 14.13 pp 190.5 pp16k 240.6 vram [4.22, 13.01] acc 0.597 smoke 8 load 3.4 noise 0.25 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
- frozen r2: err none; tg 15.98 @4K 15.04 pp 194.1 pp16k 264.2 vram [4.22, 13.01] acc 0.665 smoke 8 load 2.7 noise 0.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
- ts42 r1: err none; tg 15.76 @4K 14.19 pp 234.1 pp16k 279.1 vram [5.95, 11.27] acc 0.617 smoke 8 load 11.3 noise 0.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0} | G2 vs base: top1 0.991 kl 0.0007; 32-120 tok (18): top1 0.994 kl 0.0005
- ts42 r2: err none; tg 17.52 @4K 14.49 pp 209.0 pp16k 275.2 vram [5.95, 11.27] acc 0.627 smoke 8 load 3.0 noise 0.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0} | G2 vs base: top1 0.990 kl 0.0008; 32-120 tok (18): top1 0.994 kl 0.0005
- ts42-d0 r1: err none; tg 17.12 @4K 16.26 pp 234.2 pp16k 275.8 vram [8.99, 7.85] acc 0.607 smoke 8 load 3.7 noise 0.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0} | G2 vs base: top1 0.993 kl 0.0008; 32-120 tok (18): top1 0.994 kl 0.0005
- ts42-d0 r2: err none; tg 17.23 @4K 15.23 pp 217.2 pp16k 271.7 vram [8.99, 7.85] acc 0.617 smoke 8 load 3.8 noise 0.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0} | G2 vs base: top1 0.988 kl 0.0009; 32-120 tok (18): top1 0.994 kl 0.0005
- smtensor r2: err none; tg 16.36 @4K 15.84 pp 110.9 pp16k - vram [7.9, 8.19] acc 0.649 smoke 8 load 4.3 noise 0.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0} | G2 vs base: top1 0.993 kl 0.0009; 32-120 tok (18): top1 0.996 kl 0.0006
  ts42 tg_4k vs base per round: +0.4%, -3.7%
  ts42 tg vs base per round: -8.8%, +9.6%
  ts42 pp vs base per round: +22.9%, +7.6%
  ts42 pp_16k vs base per round: +16.0%, +4.2%
  ts42 draft_acceptance vs base per round: +0.019, -0.038
  ts42-d0 tg_4k vs base per round: +15.0%, +1.3%
  ts42-d0 tg vs base per round: -0.9%, +7.8%
  ts42-d0 pp vs base per round: +22.9%, +11.9%
  ts42-d0 pp_16k vs base per round: +14.6%, +2.8%
  ts42-d0 draft_acceptance vs base per round: +0.010, -0.048
  smtensor tg_4k vs base per round: +5.3%
  smtensor tg vs base per round: +2.3%
  smtensor pp vs base per round: -42.8%
  smtensor draft_acceptance vs base per round: -0.016
