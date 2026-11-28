# 500K context on 2x Arc Pro B50 (MS02) - report

Status 2026-11-11 ~09:05Z: research and KV math done; 3 measured runs queued (owner cap: at most 3 passes).
They sit behind ~24 other-agent eval jobs in the FIFO, so they had not run at report time.
`summarize.py` rewrites the results table below once they finish (queued as a no-lock CPU job after them).

## KV math (ctx 524288, from GGUF metadata; kvmath.py / kvmath.txt)
VRAM: 2 x 17095 MiB (16.69 GiB) = 33.4 GiB total, less --fit margin (768 MiB/GPU) and compute buffers (~1-2.5 GiB/GPU at 512K).

| model | full-attn layers | KV B/token f16 | KV f16 | KV q8_0 | KV q4_0 | SWA cache | weights | weights + KV f16 |
|---|---|---|---|---|---|---|---|---|
| flint UD-Q4_K_XL (49 L, 14 full NoPE, 35 SWA-513, 4x128 KV) | 14 | 28672 | 14.00 G | 7.44 G | 3.94 G | 0.12 G | 23.33 G | 37.45 G |
| Qwen3.8-27B UD-Q4_K_XL (64 L, 16 full, 48 DeltaNet, 4x256 KV) | 16 | 65536 | 32.00 G | 17.00 G | 9.00 G | - | 16.34 G | 48.34 G |
| Qwen3.6-35B-A3B UD-Q4_K_XL (40 L, 10 full, 2x256 KV) | 10 | 20480 | 10.00 G | 5.31 G | 2.81 G | - | 20.81 G | 30.81 G |
| Gemma4-26B-A4B q4_0 (5 global 2x512, 25 SWA-1024) | 5 | 20480 | 10.00 G | 5.31 G | 2.81 G | 0.39 G | 13.43 G | 23.82 G |
| Ripple-65B IQ3_XXS (16 full 8x128) | 16 | 65536 | 32.00 G | 17.00 G | 9.00 G | 0.50 G | 26.0 G | 58.5 G |

Findings:
- **flint**: SWA works as hoped. llama.cpp keeps only window+ubatch cells (513+1024, padded to 1792) for the 35 SWA layers (`--swa-full` off), so only the
  14 full layers scale with context: 28 KiB/token, 14 GiB at 512K. The full layers are **NoPE** (GGUF rope_pattern; the vendor card says the same), so
  >262K needs no YaRN (RoPE only in 513-token windows). It does not fit fully on GPU (37.5 G + buffers), but MoE experts are 21.5 G (~0.46 G/layer), so --fit
  can move ~20 layers' experts (~9-10 G) to system RAM. KV stays f16 on GPU, which matches the owner order (offload weights, not KV quant).
- **Qwen3.8-27B**: 64 KiB/token, the worst of the candidates. f16 KV at 512K is 32 G, more than both GPUs before weights. Even q8_0 (17 G + 16.3 G weights)
  does not fit. Only q4_0 KV (9 G -> ~25 G + buffers) fits on GPU. KV in RAM (-nkvo) is already measured at 256K: 10/10 needles, but 0.41 t/s decode and 184 t/s prefill,
  so at 500K it would be ~0.2 t/s and ~1.5 h of prefill: it works, but you can't use it. Spreading KV over the second GPU is already the case with -sm layer. It is still short by ~15 G.
  A partial approach (-ngl < all, plus -ot to send the weights back to GPU, leaving only some attention layers' KV/attention on CPU) still puts CPU attention on
  ~10 of 16 layers, so it is not worth a pass. A smaller weight quant (IQ3, ~12 G) plus q8 KV (17 G) is ~29 G: borderline, and it needs a download plus a KLD check (not done).
- **Qwen3.6-35B-A3B**: 20 KiB/token, 10 G at 512K. It needs only ~3-4 G of experts on CPU. It is already proven 10/10 at 256K (pp 550, tg 27), and Qwen documents YaRN x4 to 1M.
  This is the fallback.
- Gemma4-26B would fit 512K f16 fully on GPU (23.8 G), but it is untested beyond 262K (YaRN on proportional RoPE). It was dropped under the 3-pass cap.
- Ripple-65B (58 G) and Qwen3.8-Flash-Next IQ1_S (62 G of weights) are out.
- The log line `failed to fit params ... n_gpu_layers already set by user` appears on every `-ngl 99` run, including good ones (35B 256K, 10/10), so it is
  not a spill marker. The queued runs omit -ngl so --fit actually places tensors. run.sh aborts if --fit reports a failure, kills on prefill < 30 t/s over 5 min
  (spill guard), and snapshots drm fdinfo VRAM/system usage.

## Runs (queued, evalq FIFO; fill 500000 tokens, 10 needles + 6 three-hop chains in one prompt)
| job | model | ctx | KV | placement | rope | why |
|---|---|---|---|---|---|---|
| 0029 flint-512k-f16 | flint | 524288 | f16/f16 | --fit auto (experts overflow to RAM), -sm layer | none (NoPE) | main candidate |
| 0030 q36-512k-f16-yarn2 | Qwen3.6-35B-A3B | 524288 | f16/f16 | --fit auto, -sm layer | yarn x2, orig 262144 | fallback |
| 0033 q38-512k-q4-yarn2 | Qwen3.8-27B | 524288 | q4_0/q4_0 | --fit auto, -sm layer | yarn x2, orig 262144 | only 27B config that fits; KV quant as the last resort |

Expected (not measured): flint prefill ~25-40 min for 500K (attention cost ~1.4x the 35B model), tg ~8-15 t/s; 35B ~23 min prefill; 27B ~60 min prefill.

## Results
<!-- RESULTS -->
| run | ctx | KV | KV place | rope | needles | multi-hop (hop acc) | pp t/s | tg t/s | spill | error |
|---|---|---|---|---|---|---|---|---|---|---|

<!-- /RESULTS -->

## Verdict (provisional, before measurements)
- Best path to 500K: **flint, f16 KV on GPU, experts partly in system RAM, no rope scaling**. Its SWA + NoPE design makes 500K cheap (14 GiB KV), and it is the only
  requested model that reaches 500K without KV quantisation or RAM-resident KV. The fallback is Qwen3.6-35B-A3B with YaRN x2 (10 GiB KV).
- Qwen3.8-27B cannot reach 500K usably on 2x16 GB without q4 KV. Its KV (64 KiB/token) alone exceeds total VRAM at f16, and RAM-resident KV is ~0.2 t/s.
  To unblock it, you need more VRAM (a third GPU, or 24 GB+ cards), or a ~3-bit weight quant plus q8 KV (needs download approval and a KLD check).
- Open risks: flint quality past its documented 262K (NoPE should extrapolate, but this is unmeasured), and the prefill time at 500K.
