# fasweep ab2 (baseline speed-off)

A/A (baseline r1 vs r2) G2: top1 0.994 kl 0.0007 exact 20/24
- ident-off r1: err none; tg - @4K - pp - acc - smoke None load 2.1 cache_unstable True swap 0.0 logs {'LLAMA_ALIAS_MERGE: aliased': 0, 'failed to allocate': 0}
- ident-on r1: err none; tg - @4K - pp - acc - smoke None load 3.3 cache_unstable True swap 0.0 logs {'LLAMA_ALIAS_MERGE: aliased': 1, 'failed to allocate': 0}
- speed-off r1: err none; tg 18.20 @4K 18.93 pp 242.1 acc 0.597 smoke 8 load 2.5 cache_unstable True swap 0.0 logs {'LLAMA_ALIAS_MERGE: aliased': 0, 'failed to allocate': 0}
- speed-off r2: err none; tg 18.14 @4K 19.17 pp 238.1 acc 0.602 smoke 8 load 3.0 cache_unstable True swap 0.0 logs {'LLAMA_ALIAS_MERGE: aliased': 0, 'failed to allocate': 0}
- speed-on r1: err none; tg 18.94 @4K 20.37 pp 246.1 acc 0.631 smoke 8 load 2.8 cache_unstable True swap 0.0 logs {'LLAMA_ALIAS_MERGE: aliased': 2, 'failed to allocate': 0} | G2 vs base: top1 0.991 kl 0.0008; 32-120 tok (18): top1 0.992 kl 0.0005
- speed-on r2: err none; tg 18.65 @4K 18.43 pp 241.1 acc 0.609 smoke 8 load 3.2 cache_unstable True swap 0.0 logs {'LLAMA_ALIAS_MERGE: aliased': 2, 'failed to allocate': 0} | G2 vs base: top1 0.992 kl 0.0009; 32-120 tok (18): top1 0.992 kl 0.0005
  IDENT ident-on vs ident-off r1 37-47 tok: text 10/12, text+logprobs 0/12, first diff step [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
  IDENT ident-on vs ident-off r1 all: text 10/12, text+logprobs 0/12, first diff step [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
  speed-on tg_4k vs base per round: +7.6%, -3.9%
  speed-on tg vs base per round: +4.0%, +2.9%
  speed-on pp vs base per round: +1.7%, +1.3%
  speed-on draft_acceptance vs base per round: +0.034, +0.007
