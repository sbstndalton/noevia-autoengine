# Next-layer expert predictor: design (2026-11-14 08:15Z, code-only; GPU steps after 13:05Z)

## Why this is needed
- The MoE router is exact for its own layer. A predictor only adds lead time: it guesses layer l+1's experts before
  layer l+1's router runs, so they can be read from NVMe, or copied to a GPU tier, while layer l computes.
- We already have a router-based predictor. InferSSD's `build_moe_prefetch_hint` (`engine/llama/src/llama-graph.cpp:2208`)
  runs layer l+1's router on layer l's `ffn_inp` and passes the top-k to the SSD sink (`src/ssd/cpu-runtime.h:545,613`).
- Its GPU version (b50-cache "nextmix") was withdrawn, ITERATIONS:122. Prefetch hits rose 56 %, but decode did not
  move (paired 4K mean -3.6 %). The likely cause is the ~6 extra GPU kernels per layer (norm, mat-mul, softmax, bias
  add, argsort). **Hit rate was not the problem; kernel count was.**
- Nobody has measured the hint's own accuracy.

## Measured today (offline, CPU only)
`tools/route_predict.py` on b50-cache's 0300 Flash-Next decode trace, now vendored as
`state/traces/flashnext-0300-trace.bin`. The trace has 3,591 decode tokens, 48 MoE layers, 512 experts and 10 experts
per route. The test split is every third request segment (1,179 tokens), and the predictor never sees it in training.
The mix weights are fixed and were not tuned on the test split. Output: `state/predict/flashnext-0300-recall.json`.

Recall@M of layer l+1's 10 experts:

| predictor (cost) | M=10 | M=16 | M=32 | M=64 |
|---|---|---|---|---|
| static: top-M by training frequency (= a static hot set) | 0.096 | 0.133 | 0.226 | 0.371 |
| prev: same layer at the previous token | 0.383 | 0.410 | 0.466 | 0.567 |
| markov: P(e' at l+1 \| this token's experts at l) | 0.365 | 0.464 | 0.603 | 0.728 |
| **mix**: markov + prev + static prior | **0.378** | **0.482** | **0.629** | **0.779** |

What the numbers say:
1. A static hot set is weak per layer and per token: 32 slots catch 23 % of routes. The "top 20 % take 60 %" figure
   is over 102 experts per layer, which is a much larger budget.
2. Tokens repeat their experts: the previous token's 10 experts cover 38 % of this token's.
3. Expert ids alone, already on the host for CPU or SSD experts, give 63 % recall at 32 candidates, with no GPU kernel
   and no model weights.

## Design: two stages, the cheaper one first
**Stage A: an id-based predictor on the host (Rust, no GPU kernels).**
- Data: per (layer l, expert e), the top 128 successors at l+1 with their P(e' | e) as (u16 id, f16 prob). 47 x 512 x
  128 x 4 B = 12.3 MB per model, built offline from a decode trace. Add `rust/expert-predict` (lib plus a
  table-builder bin, same trace reader as `rust/verify-batch/src/trace.rs`).
- Run time: `aep_predict(layer, ids, n, out, m)`. Score = sum of the rows of this token's layer-l ids, plus w_prev for
  the previous token's l+1 set (kept in the predictor), plus w_static x prior. Partial top-m on 512 candidates: a few
  µs per layer on one core, well under 1 % of the ~54 ms token.
- Hook: at the `cpu-runtime.h` call sites, where layer l's ids are already on the host because the CPU sink computes
  them. Feed `aep_predict` output into the existing `prefetch_hint(layer + 1, ...)`. The graph-side
  `build_moe_prefetch_hint` is then not built, which removes ~6 GPU kernels per layer instead of adding them.
- MTP verify (3 rows): predict from the union of the rows' ids. VERIFY-BATCH-PLAN puts the union at ~22 experts per
  layer, so use m = 32-48.
- Switch: `AE_EXPERT_PREDICT=<table>` (unset = today's behaviour). The table is per model weights, not per quant:
  routing follows the weights. A table from the QA trace may not fit Noevia traffic, so rebuild it from a QA trace of
  that model before relying on it.

**Stage B: a fused router hint, only if A is clearly worse than the real router hint.**
- Both routers read RMS-normalised `ffn_inp`, each with its own norm weight. Fold the norm weights into the router
  rows offline (G' = G ⊙ w), then stack [G'_l ; G'_{l+1}] into one mat-mul on the shared normalised input. That adds
  ~2.5 MiB of BF16 weight reads per layer (13-28 µs at the 90-200 GB/s BF16 reads measured on Flash-Next) and no new launch.
- Read back the 512 hint logits with the ids we already read back, and take the top-k on the host. That removes the
  softmax and argsort kernels: softmax is monotonic, but sigmoid gating plus `exp_probs_b` needs the bias added on
  the host.
- Cost: a graph change in `build_moe_ffn` per architecture (qwen4exp first) plus a GGUF-load-time weight transform.
  It is C++, so it needs the owner's rule check. It is a port of InferSSD's hint, rearranged, not new maths.

## Gates and order (GPU, after 13:05Z, B50 lock)
1. **Router-hint accuracy (one job, ~5 GPU-min).** engine/llama has no AECT trace writer (it is only on the unmerged
   `cache` branch, in the engine/inferssd tree), and the sink keeps no hint-vs-actual statistic.
   - `kimi_cpu_sink_prefetch_hint` (`ggml/src/ggml-cpu/ssd/cpu-sink.cpp`) stores the hint (layer, up to 64 ids).
   - Add glue at the next `run_activation` of that layer: pass the stored hint and the actual ids to a Rust counter
     (`aep_hint_score` in rust/expert-predict, recall at 10/16/32). Run Stage A's `aep_predict` beside it on the same
     ids.
   - Print both at sink teardown, behind `AE_EXPERT_PREDICT_SCORE=1`. That is two glue call sites, with the logic in
     Rust (the HOTX pattern).
   - Run the 0300 prompts on the Flash-Next SSD-tier config (040a).
   - **Gate:** if mix@32 >= 0.9 x hint@32, do Stage A only.
2. **Stage A in an SSD-tier config** (Flash-Next 040a, and Phase-2 models that don't fit RAM). ABAB per ae-speed v1,
   with `AE_EXPERT_PREDICT` set vs unset and the graph hint off in both. Telemetry: prefetch hits and miss stall ms
   per token.
   - **Keep rule:** decode @4K faster in both pairs, and greedy output byte-identical. Prefetch only changes what is
     resident, never what is computed.
3. **The n-cpu-moe default (Flash-Next ncm 42, experts in RAM, computed on the CPU).** A predictor cannot cut CPU
   expert work there. Its only use is dynamic admission to spare GPU VRAM: copy predicted experts during layer l's GPU
   work. Before any code, check that one predicted expert set (m x expert bytes from the GGUF) copies in less time
   than layer l's GPU kernels, and that the hit gain beats the copy cost. The static hot pin's +24 % was withdrawn
   (li75), so there is no measured base yet.
4. **Stage B** only if gate 1 fails.

## Not pursued
- Trained predictors (PowerInfer-style MLP): PORT-CANDIDATES rows 8-9, do not port. They need ReLU sparsity, and
  their extra kernels cost what nextmix cost.
- Two-layers-ahead prediction (MoMoE `MOMOE_PREDICT2`): measure l+2 recall with the same tool first. Lead time beyond
  one layer only matters if one layer's compute is shorter than one NVMe read.

## Stage A crate (branch expredict, 2026-11-14 08:18Z)
`rust/expert-predict`: table builder and held-out eval (`expert-predict build|eval <trace>`), predictor
`Predictor::observe_and_predict`, and the C ABI `aep_open/aep_predict/aep_reset/aep_close`. 4 tests pass (devrun).
Parity with tools/route_predict.py on the 0300 trace, through the serialised u16 table: mix 0.378 / 0.484 / 0.632 /
0.782 at M = 10/16/32/64 (Python 0.378 / 0.482 / 0.629 / 0.779). Python adds the prior only for the top 128 experts;
the crate adds it for all. ~887k predictions run in ~3.6 s wall in the eval, about 3-4 µs per layer call. The table is
12.4 MB (`build --all`). The engine hook (the cpu-runtime.h prefetch_hint call sites, `AE_EXPERT_PREDICT`) is not
written yet. It needs a compile and the gate-1 hint-accuracy job first.
