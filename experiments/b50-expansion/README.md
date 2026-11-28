# Inference expansion test: 2x Intel Arc Pro B50 (MS02)

Started 2026-11-10. Host: Ubuntu 26.04, kernel 7.0, `xe` driver, 61 GB RAM, 2x Arc Pro B50 (16 GB each, PCIe 5.0 x8).
Engine under test: llama.cpp build 11804 (SYCL, IntelLLVM 2026.1) unless stated. All workloads synthetic. One model at a time, GPU lock via `flock`.

Layout: `harness/` (bench and context-fill scripts), `results/` (raw outputs, copied from the server), `adapt-strata-to-other-moe.md` (design study written by an Opus agent; estimates only, nothing in it was measured).

## Findings so far (measured)

* SYCL is about 2x faster than Vulkan on one B50 (Qwen3.5-4B Q8: pp512 2115 / tg 29.6 vs 1238 / 13.7).
* Both cards: Qwen3.6-35B-A3B Q4_K_XL (20.8 GiB) `-fa 1 -ub 1024`: layer split pp1024 968, tg 44.3 (42.1 at 8K depth); `-sm tensor` + `GGML_SYCL_DEV2DEV_MEMCPY=2`: pp 926, tg 47.5 (46.5 at 8K).
* gemma-4 26B-A4B Q4_0: layer pp 1112 / tg 33.2; tensor pp 789 (-29%) / tg 37.3 (+12%).
* `-sm row` fails to load on SYCL. `ZES_ENABLE_SYSMAN=1` has no measurable effect. q8_0 KV roughly halves decode at 128K vs f16 (18 vs 27 t/s).
* Context fill, 10 hidden 6-digit codes at even depths, thinking off (35B, both cards, f16 KV):

| Run | Prompt tokens | Prefill t/s | Decode t/s | Needles |
|---|---|---|---|---|
| layer, 32K | 27.7K | 825 | 38.0 | 10/10 |
| layer, 128K | 114.7K | 694 | 27.4 | 10/10 |
| tensor, 128K | 114.7K | 701 | 35.3 | 10/10 |
| layer, 256K | 239.7K | 535 | 19.7 | 10/10 |
| tensor, 256K | 239.7K | 550 | 27.0 | 10/10 |
| layer, 256K, q8_0 KV | 239.7K | 531 | 11.0 | 10/10 |

* Qwen3.5-9B Q4_K_XL, one card, 256K f16 KV: 7/10 needles, prefill 685, decode 11.3 t/s (the small model degrades at full context).
* Rows scored 0 in the first-run `ctx-*` files (without `-v2`) are a scorer bug (answer keys prefixed with "Project "); fixed in `harness/ctxtest.py`, reruns marked `-v2`.

## Not yet measured

Strata on the B50s (agent running), llama.cpp `--moe-cache-mib` (present in the SYCL build, per `--help`) on Qwen3.8-Flash-Next, MTP speculative decoding, dense Qwen3.8-27B, flint, 500K context with YaRN, quant sweeps.
