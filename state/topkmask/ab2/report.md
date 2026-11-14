# fnsweep ab2 (baseline speed-off)

A/A (baseline r1 vs r2) G2: top1 0.989 kl 0.0009 exact 17/24
- speed-off r1: err none; tg 17.88 @4K 18.98 pp 236.1 acc 0.583 smoke 8 load 2.8 noise_cores 0.0 load_max 12.96 cache_unstable True swap 0.0 logs {'fused top-k mask not supported': 2, 'fused top-k mask enabled': 0, 'GGML_SYCL_TOP_K_MASK: 1': 0, 'failed to allocate': 0}
- speed-off r2: err none; tg 18.18 @4K 18.30 pp 241.5 acc 0.624 smoke 8 load 3.1 noise_cores 0.0 load_max 12.67 cache_unstable True swap 0.0 logs {'fused top-k mask not supported': 2, 'fused top-k mask enabled': 0, 'GGML_SYCL_TOP_K_MASK: 1': 0, 'failed to allocate': 0}
- speed-on r1: err none; tg 18.75 @4K 18.63 pp 242.7 acc 0.627 smoke 8 load 2.8 noise_cores 0.0 load_max 12.36 cache_unstable True swap 0.0 logs {'fused top-k mask not supported': 0, 'fused top-k mask enabled': 0, 'GGML_SYCL_TOP_K_MASK: 1': 0, 'failed to allocate': 0} | G2 vs base: top1 0.989 kl 0.0009; 32-120 tok (18): top1 0.992 kl 0.0005
- speed-on r2: err none; tg 18.35 @4K 18.84 pp 244.9 acc 0.597 smoke 8 load 2.4 noise_cores 0.0 load_max 19.46 cache_unstable True swap 0.0 logs {'fused top-k mask not supported': 0, 'fused top-k mask enabled': 0, 'GGML_SYCL_TOP_K_MASK: 1': 0, 'failed to allocate': 0} | G2 vs base: top1 0.991 kl 0.0008; 32-120 tok (18): top1 0.992 kl 0.0005
  speed-on tg_4k vs base per round: -1.8%, +2.9%
  speed-on tg vs base per round: +4.9%, +0.9%
  speed-on pp vs base per round: +2.8%, +1.4%
  speed-on draft_acceptance vs base per round: +0.044, -0.026
