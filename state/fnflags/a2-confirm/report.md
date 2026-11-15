# fnsweep a2-confirm (baseline ob32)

A/A (baseline r1 vs r2) G2: top1 0.987 kl 0.0007 exact 16/24
- ob32 r1: err none; tg - @4K - pp - pp16k - vram [4.18, 12.92] acc - smoke 8 load 2.5 noise 0.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
    ttft median prompt_ms: 24:572 32:732 40:1437 48:1330 64:1563 96:1622 128:1911 192:2035
- ob32 r2: err none; tg - @4K - pp - pp16k - vram [4.18, 12.92] acc - smoke 8 load 8.2 noise 0.79 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
    ttft median prompt_ms: 24:880 32:901 40:1690 48:1508 64:1763 96:2024 128:2355 192:2462
- ob128 r1: err none; tg - @4K - pp - pp16k - vram [4.18, 12.92] acc - smoke 8 load 6.2 noise 0.0 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0} | G2 vs base: top1 0.989 kl 0.0009; 32-120 tok (18): top1 0.992 kl 0.0006
    ttft median prompt_ms: 24:570 32:751 40:851 48:907 64:1080 96:1377 128:1690 192:2146
- ob128 r2: err none; tg - @4K - pp - pp16k - vram [4.18, 12.92] acc - smoke 8 load 17.3 noise 1.08 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0} | G2 vs base: top1 0.989 kl 0.0008; 32-120 tok (18): top1 0.992 kl 0.0005
    ttft median prompt_ms: 24:941 32:1074 40:1202 48:1301 64:1489 96:1751 128:2063 192:2438
- dub-def r2: err none; tg - @4K - pp - pp16k - vram [5.29, 14.91] acc - smoke None load 13.4 noise 0.41 cache_unstable True swap 0.1 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
- dub512 r2: err none; tg - @4K - pp - pp16k - vram [5.29, 14.26] acc - smoke None load 5.5 noise 0.15 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
- dub256 r2: err none; tg - @4K - pp - pp16k - vram [5.29, 13.94] acc - smoke None load 3.7 noise 0.11 cache_unstable True swap 0.0 logs {'MTP draft head trimmed to': 0, '[FA-SPARSE]': 0, 'OVERFLOW': 0, 'failed to allocate': 0, 'GGML_ASSERT': 0}
  ob128 ttft vs base r1: 24:-0% 32:+3% 40:-41% 48:-32% 64:-31% 96:-15% 128:-12% 192:+5%
  ob128 ttft vs base r2: 24:+7% 32:+19% 40:-29% 48:-14% 64:-16% 96:-14% 128:-12% 192:-1%
