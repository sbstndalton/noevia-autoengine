# fnsweep ab (baseline hyg0)

A/A (baseline r1 vs r2) G2: top1 0.994 kl 0.0007 exact 20/24
  NOISY (noise_cores None) - hyg0 r1: err none; tg 18.56 @4K 19.55 pp 237.0 acc 0.631 smoke 8 load 1.9 cache_unstable True swap 0.0 logs {'CPU_REPACK model buffer size': 0, 'repack: ': 0, 'failed to allocate': 0}
    faults majflt_window 146093 | 0.00.869.564 I srv    load_model: loading model '/m/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
  NOISY (noise_cores None) - hyg0 r2: err none; tg 17.60 @4K 15.10 pp 216.2 acc 0.562 smoke 8 load 4.4 cache_unstable True swap 0.0 logs {'CPU_REPACK model buffer size': 0, 'repack: ': 0, 'failed to allocate': 0}
    faults majflt_window 309791 | 0.00.294.461 I srv    load_model: loading model '/m/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
  NOISY (noise_cores None) - hyg1 r1: err none; tg 18.74 @4K 18.98 pp 253.8 acc 0.621 smoke 8 load 2.9 cache_unstable True swap 0.0 logs {'CPU_REPACK model buffer size': 0, 'repack: ': 0, 'failed to allocate': 0} | G2 vs base: top1 0.985 kl 0.0006; 32-120 tok (18): top1 0.990 kl 0.0004
    faults majflt_window 8940 | 0.00.902.575 I srv    load_model: loading model '/m/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
  NOISY (noise_cores None) - hyg1 r2: err none; tg 18.56 @4K 20.13 pp 257.8 acc 0.617 smoke 8 load 3.8 cache_unstable True swap 0.0 logs {'CPU_REPACK model buffer size': 0, 'repack: ': 0, 'failed to allocate': 0} | G2 vs base: top1 0.991 kl 0.0007; 32-120 tok (18): top1 0.994 kl 0.0004
    faults majflt_window 9584 | 0.00.920.303 I srv    load_model: loading model '/m/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
  hyg1 tg_4k vs base per round: -2.9%, +33.3%
  hyg1 tg vs base per round: +0.9%, +5.5%
  hyg1 pp vs base per round: +7.1%, +19.2%
  hyg1 draft_acceptance vs base per round: -0.010, +0.054
  hyg1 window major faults vs base per round: 8940/146093 = 0.06x, 9584/309791 = 0.03x
