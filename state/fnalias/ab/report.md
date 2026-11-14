# fasweep ab (baseline speed-off)

A/A (baseline r1 vs r2) G2: top1 0.989 kl 0.0006 exact 17/24
- ident-off r1: err none; tg - @4K - pp - acc - smoke None load 3.1 cache_unstable True swap 0.0 logs {'LLAMA_ALIAS_MERGE: aliased': 0, 'failed to allocate': 0}
- ident-on r1: err none; tg - @4K - pp - acc - smoke None load 3.6 cache_unstable True swap 0.0 logs {'LLAMA_ALIAS_MERGE: aliased': 0, 'failed to allocate': 0}
  NOISY (load > 6) - speed-off r1: err none; tg 17.95 @4K 14.02 pp 223.2 acc 0.583 smoke 8 load 3.4 cache_unstable True swap 0.0 logs {'LLAMA_ALIAS_MERGE: aliased': 0, 'failed to allocate': 0}
  NOISY (load > 6) - speed-off r2: err none; tg 17.95 @4K 18.99 pp 231.1 acc 0.602 smoke 8 load 4.2 cache_unstable True swap 0.0 logs {'LLAMA_ALIAS_MERGE: aliased': 0, 'failed to allocate': 0}
  NOISY (load > 6) - speed-on r1: err none; tg 18.27 @4K 18.87 pp 234.3 acc 0.576 smoke 8 load 3.3 cache_unstable True swap 0.0 logs {'LLAMA_ALIAS_MERGE: aliased': 0, 'failed to allocate': 0} | G2 vs base: top1 0.990 kl 0.0009; 32-120 tok (18): top1 0.994 kl 0.0006
  NOISY (load > 6) - speed-on r2: err none; tg 18.76 @4K 15.78 pp 228.0 acc 0.627 smoke 8 load 3.7 cache_unstable True swap 0.0 logs {'LLAMA_ALIAS_MERGE: aliased': 0, 'failed to allocate': 0} | G2 vs base: top1 0.995 kl 0.0009; 32-120 tok (18): top1 0.998 kl 0.0006
  IDENT ident-on vs ident-off r1 37-47 tok: text 11/12, text+logprobs 0/12, first diff step [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
  IDENT ident-on vs ident-off r1 all: text 11/12, text+logprobs 0/12, first diff step [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
  speed-on tg_4k vs base per round: +34.6%, -16.9%
  speed-on tg vs base per round: +1.8%, +4.5%
  speed-on pp vs base per round: +5.0%, -1.3%
  speed-on draft_acceptance vs base per round: -0.007, +0.025
