# fnsweep ab2 (baseline hyg0)

A/A (baseline r1 vs r2) G2: top1 0.991 kl 0.0008 exact 18/24
- hyg0 r1: err none; tg 18.37 @4K 16.76 pp 235.4 acc 0.628 smoke 8 load 3.0 cache_unstable True swap 0.0 logs {'CPU_REPACK model buffer size': 0, 'repack: ': 0, 'failed to allocate': 0}
    faults majflt_window 254839 | 0.00.742.987 I srv    load_model: loading model '/m/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
- hyg0 r2: err none; tg 17.82 @4K 19.93 pp 238.3 acc 0.585 smoke 8 load 4.5 cache_unstable True swap 0.0 logs {'CPU_REPACK model buffer size': 0, 'repack: ': 0, 'failed to allocate': 0}
    faults majflt_window 198578 | 0.00.152.999 I srv    load_model: loading model '/m/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
- hyg1 r1: err none; tg 18.68 @4K 18.77 pp 257.3 acc 0.631 smoke 8 load 8.1 cache_unstable True swap 0.0 logs {'CPU_REPACK model buffer size': 0, 'repack: ': 0, 'failed to allocate': 0} | G2 vs base: top1 0.993 kl 0.0007; 32-120 tok (18): top1 0.992 kl 0.0003
    faults majflt_window 9330 | 0.00.942.852 I srv    load_model: loading model '/m/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
- hyg1 r2: err none; tg 18.49 @4K 19.15 pp 257.2 acc 0.602 smoke 8 load 7.6 cache_unstable True swap 0.0 logs {'CPU_REPACK model buffer size': 0, 'repack: ': 0, 'failed to allocate': 0} | G2 vs base: top1 0.994 kl 0.0007; 32-120 tok (18): top1 0.994 kl 0.0004
    faults majflt_window 9500 | 0.00.861.126 I srv    load_model: loading model '/m/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
  hyg1 tg_4k vs base per round: +12.0%, -3.9%
  hyg1 tg vs base per round: +1.7%, +3.7%
  hyg1 pp vs base per round: +9.3%, +7.9%
  hyg1 draft_acceptance vs base per round: +0.003, +0.016
  hyg1 window major faults vs base per round: 9330/254839 = 0.04x, 9500/198578 = 0.05x
