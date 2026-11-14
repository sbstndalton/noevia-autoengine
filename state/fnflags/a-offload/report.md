# fnsweep a-offload (baseline ob32)

A/A (baseline r1 vs r2) G2: top1 0.996 kl 0.0008 exact 21/24
- ob32 r1: err none; tg - @4K - pp - pp16k - vram [4.18, 12.92] acc - smoke 8 load 11.2 noise 0.65 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
    ttft median prompt_ms: 24:696 32:892 40:1555 48:1472 64:1646 96:1777 128:2116 192:2406
- ob32 r2: err none; tg - @4K - pp - pp16k - vram [4.18, 12.92] acc - smoke 8 load 13.9 noise 0.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
    ttft median prompt_ms: 24:574 32:710 40:1533 48:1387 64:1561 96:1706 128:2061 192:2180
- ob64 r1: err none; tg - @4K - pp - pp16k - vram [4.18, 12.92] acc - smoke 8 load 12.6 noise 0.07 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0} | G2 vs base: top1 0.994 kl 0.0009; 32-120 tok (18): top1 0.994 kl 0.0005
    ttft median prompt_ms: 24:817 32:850 40:938 48:974 64:1104 96:1883 128:2315 192:2422
- ob64 r2: err none; tg - @4K - pp - pp16k - vram [4.18, 12.92] acc - smoke 8 load 5.5 noise 0.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0} | G2 vs base: top1 0.993 kl 0.0009; 32-120 tok (18): top1 0.994 kl 0.0006
    ttft median prompt_ms: 24:598 32:761 40:859 48:916 64:1098 96:2272 128:2250 192:2312
- ob96 r1: err none; tg - @4K - pp - pp16k - vram [4.18, 12.92] acc - smoke 8 load 11.4 noise 1.49 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0} | G2 vs base: top1 0.991 kl 0.0008; 32-120 tok (18): top1 0.992 kl 0.0005
    ttft median prompt_ms: 24:974 32:996 40:1198 48:1279 64:1367 96:1869 128:2466 192:2486
- ob96 r2: err none; tg - @4K - pp - pp16k - vram [4.18, 12.92] acc - smoke 8 load 7.7 noise 0.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0} | G2 vs base: top1 0.989 kl 0.0010; 32-120 tok (18): top1 0.992 kl 0.0006
    ttft median prompt_ms: 24:569 32:703 40:868 48:905 64:1099 96:1375 128:1894 192:2031
- ob128 r1: err none; tg - @4K - pp - pp16k - vram [4.18, 12.92] acc - smoke 8 load 13.9 noise 1.46 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0} | G2 vs base: top1 0.992 kl 0.0009; 32-120 tok (18): top1 0.994 kl 0.0005
    ttft median prompt_ms: 24:905 32:1092 40:1268 48:1347 64:1497 96:1955 128:2230 192:2481
- ob128 r2: err none; tg - @4K - pp - pp16k - vram [4.18, 12.92] acc - smoke 8 load 7.2 noise 0.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0} | G2 vs base: top1 0.993 kl 0.0009; 32-120 tok (18): top1 0.994 kl 0.0006
    ttft median prompt_ms: 24:545 32:688 40:802 48:849 64:1021 96:1349 128:1627 192:1985
  ob64 ttft vs base r1: 24:+17% 32:-5% 40:-40% 48:-34% 64:-33% 96:+6% 128:+9% 192:+1%
  ob64 ttft vs base r2: 24:+4% 32:+7% 40:-44% 48:-34% 64:-30% 96:+33% 128:+9% 192:+6%
  ob96 ttft vs base r1: 24:+40% 32:+12% 40:-23% 48:-13% 64:-17% 96:+5% 128:+17% 192:+3%
  ob96 ttft vs base r2: 24:-1% 32:-1% 40:-43% 48:-35% 64:-30% 96:-19% 128:-8% 192:-7%
  ob128 ttft vs base r1: 24:+30% 32:+22% 40:-18% 48:-9% 64:-9% 96:+10% 128:+5% 192:+3%
  ob128 ttft vs base r2: 24:-5% 32:-3% 40:-48% 48:-39% 64:-35% 96:-21% 128:-21% 192:-9%
