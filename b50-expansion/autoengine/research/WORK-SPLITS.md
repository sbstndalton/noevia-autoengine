# Work splits for the 27B and Flash-Next (li56): numbers, corrections, experiments

Author: autoengine research worker, 2026-11-13. This file builds on `research/WORK-SPLITS-SURVEY.md` (abbreviated "survey"), which has the code and paper references; they are not repeated here. Tags: **[M]** measured, **[C]** read from code or the GGUF header, **[E]** estimate. No GPU, docker or model runs. One host run: `tools/membw.c`.

## 0. New inputs, and corrections to the survey

| Input | Value | Tag |
|---|---|---|
| Host DRAM read bandwidth (`membw 1024 MiB`, 5 reps, load avg ~14 on a shared host) | **60.7 GB/s** at 8 threads, 50.0 GB/s at 4 threads | M (lower bound) |
| 27B VRAM at 32K ctx, tensor split + MTP n=3 (030b) | 10.28 / 10.26 GiB per card | M |
| 27B target pass, MTP n=2 (b50-link trace d01a) | 86 ms per pass for 2.17 tokens; allreduce 74.8 ms of that; draft step 3.2 ms | M |
| 27B GGUF | 65 blocks (64 + MTP L64); 16 attention layers (L3, L7, …, L63); 4 KV heads × 256; **4,096 B per layer per token f16** (2,176 B q8_0); 64 KiB per token over the model; DeltaNet layers 0–2 are 214/208/212 MiB | C |
| Flash-Next GGUF | 48 layers, 12 attention layers, 2 KV heads × 256 → **24 KiB per token f16**. QSA indexer: 4 heads × 128, top_k 2048, pooling ratio 48 | C |

Corrections:
1. **`-nkvo` runs attention on the CPU; it does not stream KV over PCIe.** `llama-graph.cpp:3321` pins every node from the KV store to the attention output to the CPU backend. The survey's PCIe explanation of the 0.41 t/s result (240K, layer split) fits the number by coincidence. What the number means: 16 × 240K × 4 KiB = 15.7 GB in 2.44 s, i.e. **6.4 GB/s of KV, about 1/10 of DRAM bandwidth** [M/E]. The likely cause is in `ggml-cpu/ops.cpp:9482`: the single-row split-KV path loops over all 24 query heads for each thread's KV chunk. Each KV head is therefore read by 6 query heads (GQA 6:1), about 94 GB per token, ~39 GB/s [E]. That loop already merges per-chunk (M, S, VKQ) partials (`ggml_flash_attn_ext_reduce_partials`). This is the softmax merge that option (b) needs, and it is MIT.
2. **How much context fits on the cards** [E from M]: about 5.6 GiB free per card (15.92 − 10.28 + 1.0 GiB of KV already counted). With 68 KiB per token (64 target + 4 for the MTP draft context's KV) that is **≈200K tokens of f16 KV** on GPU. The survey's 222–239K is too high.
3. **`--spec-draft-device` and `-otd` do nothing for the 27B's built-in MTP.** The MTP context is created on the target model (`common/speculative.cpp:2880-2885`). Only `-ot` on the target moves `blk.64`.
4. NEO and InfiniGen licences, which the survey left unchecked: both are **Apache-2.0** (GitHub API). NEO's CPU kernel is ISPC/C++ (`pacpu/`, AVX2) and its GPU side is CUDA.

## 1. Attention near the data (27B, per attention layer moved to RAM, per pass)

| ctx | KV per layer, f16 / q8_0 | (a) copy to GPU0 @26.6 GB/s | (a) copy to GPU1 @6.9 GB/s | (b) CPU attention, ideal @60.7 GB/s | (b) CPU attention, today's ggml-cpu @6.4 GB/s | (c) on GPU, per card @224 GB/s |
|---|---|---|---|---|---|---|
| 32K | 134 / 71 MB | 5.0 ms | 19.5 ms | 2.2 ms | 21 ms | 0.3 ms |
| 64K | 268 / 143 MB | 10.1 | 38.9 | 4.4 | 42 | 0.6 |
| 128K | 537 / 285 MB | 20.2 | 77.8 | 8.8 | 84 | 1.2 |

All values are [E] from [M] bandwidths. The q8_0 column scales every time by 0.53. Under a tensor split, (a) moves half the bytes per card, but GPU1's link sets the pace. (b) sends only q and out: 2 × 24 KiB per row, under 0.01 ms. It also adds about 1.2 ms of device switches per CPU island (2 × 0.6 ms [M]). Compute check for (b) [E]: 6·k FLOP per KV byte, so k = 1 needs about 0.36 TFLOP/s, which AVX2 can do. At k = 4 verify rows the CPU is compute-bound, roughly 2× slower.

**Verdict.** (c) wins up to about 200K tokens: the whole 16-layer KV at 128K is 8 GiB, which fits. Above that (256K = 17 GiB with the draft KV), about 4 layers must go to RAM. The cost per pass would be: (b) ideal 4 × 17.7 = 71 ms; (b) today about 670 ms; (a) on GPU0 161 ms. Moving 3.3 GiB of *weights* instead (14 DeltaNet layers, `-ngl`) costs about 59 ms ideal and needs no code. q8_0 KV fits 256K on GPU (8.9 GiB) but breaks the owner's rule to offload first. **Flash-Next is the case where KV in RAM pays off.** QSA attends to 48·42 + 47 = 2,063 cells per layer. A host-side gather plus upload of 12 × 2,063 × 2 KiB is **51 MB per row, 1.9 ms on GPU0, at any context length** [E]. Today the selection is a mask over the full KV (`qwen4exp.cpp:909-995`). `GGML_SYCL_SPARSE_FA=1` gathers on the device, but only for one-row decode (`fattn-sparse.cpp:141`), so MTP verify rows skip it.

Cheapest to try on our tree: the existing `-ngl` path. KV follows `dev_layer` (`llama-kv-cache.cpp:214-221`), so `-ngl 62` puts L3's KV and attention on the CPU with no new code. A per-layer KV knob alone (an env list at that line, ~10 lines) would give option (a): the scheduler would copy the KV each pass. Adding a per-layer form of the `llama-graph.cpp:3321` pin gives (b). Port order: a GQA-aware ggml-cpu FA loop (KV chunk outer, 6 query heads inner) first. That is our own ~100 lines in an MIT file, inspired by NEO's pacpu.

## 2. Hybrid layer split for the dense 27B

The scheduler runs splits in order, and CPU compute is synchronous (`ggml-backend.cpp:2220-2304`). Pipeline parallelism needs a layer split, all layers on GPU and no overrides (`llama-context.cpp:685-691`). So **CPU layers never hide behind GPU work in decode** [C]. Hiding them needs new code: Strata-style pipeline windows, with the CPU's front layers for window w+1 running on guessed-accepted tokens.

Cost per CPU layer, per pass [E]: Δ = B/BW_cpu − B/(2·0.8·224 GB/s) − 2 × 0.56 ms (its two allreduces go away). With B = 257 MB: 4.2 ms at 60.7 GB/s (6.1 ms at 70 % efficiency) − 0.7 − 1.1 = **+2.4 to +4.3 ms**. A front island (layers 0..N−1) needs no extra transfer, because the embedding is already on the CPU (`dev_input`). With k = 4 verify rows (≈0.5 G params × 4 × 2 ≈ 4 GOP per layer), the CPU may be compute-bound. That is the unknown the A/B measures. Each weight read serves 2.17 accepted tokens [M], so the cost per token is about +1.1 to +2.0 ms per CPU layer. With 3 CPU layers: pass 96 → ~103–106 ms, **21.3 → ~19.5 t/s** [E]. Once the tensor-split handshake is fixed (pass ~45 ms), the same layers cost about twice as much in relative terms.

**A/B:** `-ngl 63` puts layers 0–2 on the CPU. `n_layer_all` = 65 and `i_gpu_start = 66 − ngl` (`llama-model.cpp:1770`). These are all DeltaNet layers, so there is no KV effect and the run isolates CPU weight time. Run `-ngl 59` (layers 0–6, ≈1.6 GB) as a second point. What it calibrates: CPU ms per GB of weights at k = 1 and at k = 4. For a bigger dense model on 2 × 16 GB, the time per pass is then GPU bytes / (2 × 180 GB/s) + CPU GB × that measured figure. For example, 6 GB on the CPU would add about 100–140 ms [E].

## 3. GPU0/GPU1 asymmetry

| Split | Exchange per pass (k = 4 rows) | Link time on GPU1 | Verdict |
|---|---|---|---|
| Today: even tensor split | 134 × 20 KiB × 4 each way per card = 11 MB; logits 4 MB | 3.2 ms (GPU0 0.8) **[E]**; but the measured cost is 75 ms of host round trips **[M]** | Latency-bound; asymmetry ≈ 3 % today, ≈ 7 % after the ring fix |
| Layer split, `-ts` | 1 handoff, 80 KiB | <0.05 ms | Cards run in series: tg64 9.75 vs 15.34 t/s **[M]** |
| DeltaNet layers on GPU1 (11.5 GiB), attention + KV + head on GPU0 | 32 handoffs, 2.6 MB | 0.4 ms + 32 × 0.6 ms switches | Series; ≈115 ms vs 96 ms per pass **[E]**: no |
| MTP `blk.64` on GPU0 via `-ot` | 20 KiB of hidden state in per draft step | ~0 | Removes the draft's allreduces. Draft is about 10 % of the pass, so ≤5 % gain **[E]** |
| Any per-token KV stream | see §1 | 3.9× slower on GPU1 | Only ever from GPU0 |

Uneven `-ts` does not change the bytes an allreduce moves, because it sums whole vectors. Flash-Next already runs an asymmetric layout (layer split `-ts 83,15`, separate MTP GGUF on `--spec-draft-device SYCL0`).

## 4. Ranked experiments

Base flags: the 030b config (image `autoengine-llama:deea01d-ring`, devices 0,1, `-sm tensor -fa on -c 32768 -ub 1024 -b 2048 -ctk f16 -ctv f16 --spec-type draft-mtp --spec-draft-n-max 3`, env `GGML_SYCL_DEV2DEV_MEMCPY=2 SYCL_ENABLE_DEFAULT_CONTEXTS=0`). Add `threads: 8`, then put the arm's flags in `extra_args`; launch.py's `-ngl 99` comes first, and the last value wins. Yardstick: ae-speed v1.

| # | Experiment | Expected **[E]** | Cost | First-run flags |
|---|---|---|---|---|
| 1 | **li56 #2: 3 then 7 DeltaNet layers on CPU** | −8 % / −18 % t/s; gives CPU ms per GB at k = 4 | 0 code, 2 runs | `extra_args: ["-ngl","63"]`, then `["-ngl","59"]`; repeat with `--spec-draft-n-max 0` for k = 1. If `-ngl` with `-sm tensor` errors, run all three arms on `-sm layer` |
| 2 | CPU attention, one layer (L3 + its KV in RAM) at long context | +~12 ms per pass (today's kernel) vs +2 ms ideal at 32K | 0 code, needs a ~30K probe | `-c 65536`, `extra_args: ["-ngl","62"]` vs `["-ngl","63"]`, same 30K prompt |
| 3 | 27B f16 KV fit ceiling, all on GPU (c) | loads at 196,608, fails near 224K | 0 code | `-c 196608` (load, then @4K); then 229376 |
| 4 | GQA-aware ggml-cpu FA loop | up to 6× on (b), so 21 → ~4 ms per layer at 32K | ~100 lines of new code, MIT tree | rerun #2 |
| 5 | Per-layer KV placement knob, (a) vs (b) | §1 table | ~20 lines | env `LLAMA_KV_CPU_LAYERS=3` (new) |
| 6 | `blk.64` on GPU0 | ≤5 % | 0 code; unverified under `-sm tensor` | `extra_args: ["-ot","blk\\.64\\.=SYCL0"]` |
| 7 | Flash-Next sparse FA, no MTP, 32K | ≤4 ms per token on the non-MTP path | env only | `GGML_SYCL_SPARSE_FA=1`, `spec: none` |
| 8 | Flash-Next host-side QSA gather (KV in RAM) | 1.9 ms per row at any context; frees 3 GiB of VRAM at 128K for experts | new code (multi-row sparse FA + host gather) | — |

The largest lever overall is still the device-side ring for the tensor-split allreduce (survey §6 #1, b50-link step 2a). It is not repeated here.

## Measured (ae-speed v1, 2026-11-13, 27B V3.1 tensor + MTP n=3, threads 8)
| run | -ngl | short t/s | ms/token | Δ ms vs all-GPU | @4K t/s | prefill t/s |
|---|---|---|---|---|---|---|
| 040b | 99 (all GPU) | 21.37 | 46.8 | - | 20.57 | 413 |
| 042a | 63 | 17.86 | 56.0 | +9.2 | 17.94 | 235 |
| 042b | 59 | 15.10 | 66.2 | +19.4 | 15.05 | 145 |

- **CPU cost per dense layer ≈ 2.55 ms/pass:** (66.2 − 56.0) / 4 layers, inside the 2.4-4.3 ms estimate. The first step (+9.2 ms) is larger, probably because the output head (248k vocab) also moves to the CPU at -ngl 63. No overlap with the GPU, as predicted (serial sched).
- **Prefill suffers far more** (−43 % / −65 %): the CPU layers are on the batch path.
- **Calibration for bigger dense models:** each dense layer kept on the CPU costs ~2.5 ms/pass at 8 threads, while ~0.7 ms/layer on the B50s (46.8 ms / 64 layers). A model that does not fit must keep the CPU share small, and the draft head's verify batch amortises it only if acceptance is high (here 0.42).
