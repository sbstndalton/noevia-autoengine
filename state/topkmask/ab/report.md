# fnsweep ab (baseline speed-off)

- fit-off r1: err none; tg - @4K - pp - acc - smoke None load 3.7 noise_cores None load_max 3.66 cache_unstable True swap 0.0 logs {'fused top-k mask not supported': 2, 'fused top-k mask enabled': 0, 'GGML_SYCL_TOP_K_MASK: 1': 0, 'failed to allocate': 0}
- fit-on r1: err none; tg - @4K - pp - acc - smoke None load 2.9 noise_cores None load_max 2.86 cache_unstable True swap 0.0 logs {'fused top-k mask not supported': 0, 'fused top-k mask enabled': 2, 'GGML_SYCL_TOP_K_MASK: 1': 0, 'failed to allocate': 0}
  NOISY (noise_cores None) - speed-off r1: err none; tg 18.10 @4K 18.53 pp 227.7 acc 0.592 smoke 8 load 2.0 noise_cores None load_max 13.38 cache_unstable True swap 0.0 logs {'fused top-k mask not supported': 2, 'fused top-k mask enabled': 0, 'GGML_SYCL_TOP_K_MASK: 1': 0, 'failed to allocate': 0}
  NOISY (noise_cores None) - speed-on r1: err none; tg 18.82 @4K 19.08 pp 244.8 acc 0.631 smoke 8 load 3.3 noise_cores None load_max 12.91 cache_unstable True swap 0.0 logs {'fused top-k mask not supported': 0, 'fused top-k mask enabled': 0, 'GGML_SYCL_TOP_K_MASK: 1': 0, 'failed to allocate': 0} | G2 vs base: top1 0.993 kl 0.0008; 32-120 tok (18): top1 0.996 kl 0.0006
- long-off r1: err none; tg - @4K - pp - acc - smoke None load 3.5 noise_cores None load_max 5.49 cache_unstable True swap 0.0 logs {'fused top-k mask not supported': 2, 'fused top-k mask enabled': 0, 'GGML_SYCL_TOP_K_MASK: 1': 0, 'failed to allocate': 0}
    long 63000: prompt 63000 tok 292109 ms, tg 14.41, acc 38/49
- long-on r1: err none; tg - @4K - pp - acc - smoke None load 2.3 noise_cores None load_max 2.68 cache_unstable True swap 0.0 logs {'fused top-k mask not supported': 0, 'fused top-k mask enabled': 0, 'GGML_SYCL_TOP_K_MASK: 1': 0, 'failed to allocate': 0}
    long 63000: prompt 63000 tok 285361 ms, tg 14.46, acc 37/51
  speed-on tg_4k vs base per round: +2.9%
  speed-on tg vs base per round: +4.0%
  speed-on pp vs base per round: +7.5%
  speed-on draft_acceptance vs base per round: +0.039
  long-on long 63000 r1 vs base: same top-1 64/64, identical prefix 64
