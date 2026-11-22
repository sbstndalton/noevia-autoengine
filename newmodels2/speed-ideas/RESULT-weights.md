# RESULT-weights: what the actual weights and routing say (2026-11-22, Sonnet weight-analysis agent)

Branch `weight-analysis` (worktree `~/noevia-work/wt/weight-analysis`, tools in `tools/weights/`, raw results in `tools/weights/results/` and
`speed-ideas/weights/`). Everything here was read-only on the GGUFs (mmap, streamed, <5 GB RSS per worker, no GPU, no builds).
Models: Flash-Next `GSQ-RCO-IQ3_XXS` (conf `ladder-flashnext-iq3xxs-2gpu-mtphead`), 27B `v31/UD-Q4_K_XL` (conf `ladder-qwen38-27b-q4-2gpu-tensor-kvq8-g1bias`).
Reference for 27B error: `qwen3.8-27b-q8/Qwen3.8-27B-Q8_0.gguf` (same tensors, same shapes; errors are in the expected range, so it is the same base weights).
No higher-bit copy of Flash-Next exists on disk, so Flash-Next has no per-tensor error numbers (only expert statistics).

## Short version (plain language)

1. **Flash-Next experts are used by the *current conversation*, not by a fixed "popular" list.** A list of globally hot experts (what `flashnext-0300-hot.tsv`
   and `LLAMA_MOE_CACHE_PIN_FRAC` use) hits only 57% of expert reads at a 16 GiB budget when it was learned on other conversations; a plain LRU of the same size hits 94%
   (the engine measured 94.08% at ~19 GiB, so the simulator is right). A list learned from the conversation's *own* prefill hits 75%; the (unreachable) oracle 98.5%.
   **Pinning most of the cache to the global list is the wrong lever; keep the cache adaptive.** (Matches the measured drop to 86.5% hit when pin_frac went 0.5 -> 0.9.)
2. **A 94% hit rate still leaves 1 in 3 layers on the slow path.** At 94% route hit only 66% of (token, layer) calls have *all 10* experts resident; ~16 of 48 layers per token still
   need the miss path (host-visible ids, upload or CPU). If each such layer costs a host round trip, the hit *rate* stops mattering and the number of *miss layers* sets the speed.
   That is the best explanation for "94% hit but no gain" and it is cheap to test (see change 2).
3. **Decode traffic is mostly the dense part, not the experts.** Per decode token the engine reads ~3.6 GiB of dense/shared/router/hyper-connection weights and only ~0.8 GiB
   of routed experts (10 of 512 per layer). Of the dense part, **1.2 GiB is BF16 hyper-connection matrices (`hc_*`)**, re-quantising them to Q8_0 costs only 0.6-0.7% relative RMSE.
4. **Nothing in the weights says "prune" or "merge".** 6.3% of experts were never picked in 3,591 decode tokens (4.2% never in decode or 15k prefill tokens), norms do not
   track usage, and experts are almost orthogonal (max pairwise cosine 0.016-0.037): no merge candidates, and 14 short chats is far too little data to delete anything.
5. **The 27B Q4_K_XL is already close to balanced.** An equal-bytes re-allocation lowers weight noise by 24% *only* under a uniform-importance assumption, and Unsloth's mix
   was almost certainly chosen with an imatrix, so I do **not** recommend adopting it without an imatrix/KL run.
6. **The 26.8 GiB `per_layer_token_embd` (38% of the Flash-Next file) is a hashed n-gram table that is only gathered, never streamed**; it costs file size, not decode bandwidth or VRAM (engine already prefetches rows).
7. **Layer redundancy cannot be read from the weights** (residual-writer norms are within +-15% on 27B). I wrote the activation probe (`llama-layer-cos`, uncompiled: builds only on N5); it needs one 49K prompt.

## 1. Flash-Next expert usage

Data: `autoengine/state/traces/flashnext-0300-trace.bin` (AECT0001; 3,591 decode tokens in 14 short chat requests, ~255 tokens each, plus 15,277 prefill tokens). The raw
`trace.bin` named in the TSV header no longer exists; this file is the same trace. **Caveat: short chat, not 48K code/documents.** Re-run the analyzers on a long-context
trace before locking anything (see "How to re-run").

Model facts (from GGUF): 48 MoE layers x 512 experts, top-10, expert = gate+up+down = 1.31-2.33 MB (mean 1.75 MB, quant varies per layer: IQ2_XS/IQ2_XXS/IQ3_S/IQ3_XXS gate+up,
IQ4_NL/Q2_0 down), one layer = 0.833 GiB, all experts 40.0 GiB. Dense part is ~4.4 GiB.

| finding | number |
|---|---|
| routes carried by the top 5 / 10 / 20 / 30 / 50% of experts of a layer | 24.5 / 39.7 / 60.1 / 73.7 / 90.1% (routing entropy 8.10 of 9 bits: skewed but wide) |
| experts never routed in decode | 6.3% (2.6 GiB); never in decode *or* prefill: 4.2% (1.8 GiB); <=1 decode route: 9.7% |
| decode-vs-prefill frequency correlation per layer | 0.35 (weak: the prompt tells you little about decode globally) |
| experts shared with the previous token (same layer) | 36.5% (random: 2.0%) -> strong temporal locality, this is what an LRU eats |
| co-activation: p99 pair lift within a layer | 31x chance, i.e. some pairs fire together, but across a layer-pair table it predicts layer l+1 only to recall@20 = 0.32 (static top-20: 0.24) |
| weight similarity between experts (sampled layers 0,11,23,35,47) | max pair cosine 0.016-0.037, mean |cos| ~0.003: orthogonal, **no merge** |
| norm vs route count | correlation +0.41 (layer 0) .. -0.27: no usable "cold = small" signal |

Cache simulation at equal bytes (real per-layer expert bytes; static pins learned on the first 7 requests, tested on the last 7; LRU is one global LRU over (layer, expert)):

| budget | layer-fit route hit | global static pin hit | LRU hit | LRU: layers with all 10 hit | LRU: layers/token on miss path |
|---|---|---|---|---|---|
| 8 GiB | 18.8% | 33.3% | 85.1% | 38.5% | 29.5 |
| 12 GiB | 29.2% | 45.1% | 90.8% | 52.0% | 23.0 |
| 16 GiB | 39.6% | 56.6% | 94.4% | 65.6% | 16.5 |
| 20 GiB | 50.0% | 67.4% | 96.5% | 75.3% | 11.9 |
| 28 GiB | 68.8% | 85.3% | 98.8% | 89.4% | 5.1 |
| 32 GiB | 79.2% | 92.1% | 99.4% | 94.3% | 2.7 |

Per-request static pins (what "warm from the prompt" can reach), 12 requests, mean route hit: at 8 / 16 / 24 GiB: **pin from own prefill 58.7 / 75.2 / 85.1%**, pin from other requests'
decode (= the global list) 47.5 / 70.6 / 85.7%, oracle own-decode pin 87.2 / 98.5 / 100%. Prompt-routed pinning beats the global list at small budgets and is far below LRU
everywhere, so use the prefill routes as an LRU *seed*, never as a pin.

Engine measurements these numbers explain (`evals/logs/1200-speed5-06b`, `06c`): pin_frac 0.50 -> 94.08% hit (19 GiB cache, 28 misses/token, 49 MB/token over PCIe = ~7 ms at 6.9 GB/s);
the 0.75-0.90 pin arms and the cpu100 arm fell to ~86.5% and gave no tg gain over the plain layer fit.

### Why no gain at 94% (analysis, not yet proven)
- Per decode token the GPU-side floor is small: 4.4 GiB / (2 x 224 GB/s) = **~10 ms (~95 tok/s)**; measured 16.6 tok/s = 60 ms. About 50 ms is expert staging, CPU experts and
  synchronisation, not bandwidth.
- Hit *rate* counts experts; the cost unit is the *layer with at least one miss*, because that layer needs its ids on the host (slot lookup, upload or CPU) before it can run.
  At 94% route hit, 34% of layers (16 of 48) still do that every token; the layer-fit at the same 16 GiB has 29 CPU layers but pays one split per run of adjacent CPU layers, not one per layer.
- MTP verify rows (up to 3 tokens) make the union of experts per layer ~2-3x larger, so the per-row hit rate overstates the per-pass all-hit rate.

## 2. Per-tensor quantisation (27B UD-Q4_K_XL vs Q8_0)

Full pass over 554 weight matrices (`quant_27b.json`, `q4kxl_vs_q8.*.jsonl`). Relative RMSE vs Q8_0, parameter-weighted per type: Q4_K 7.4%, Q5_K 3.8%, Q6_K 2.0%, IQ4_XS 8.1%, IQ4_NL 8.0%, Q3_K 16.1%.

| class | GiB | bpw | mean rel RMSE | share of total weight-noise energy |
|---|---|---|---|---|
| ffn_gate | 3.26 | 4.83 | 6.3% | 22.6% |
| ffn_up | 3.40 | 5.04 | 5.5% | 18.7% |
| ffn_down | 3.47 | 5.14 | 5.3% | 16.7% |
| attn_qkv | 1.49 | 5.09 | 5.4% | 15.3% |
| token_embd | 0.67 | 4.50 | 7.1% | 7.4% (lookup only, not read per token) |
| attn_gate / attn_q | 0.91 / 0.62 | 5.18 / 5.02 | 5.0 / 5.7% | 7.2 / 6.7% |
| ssm_out / attn_output | 1.03 / 0.38 | 5.85 / 6.17 | 3.4 / 3.0% | 3.5 / 1.2% |
| output.weight | 0.97 | 6.56 | 1.9% | 0.6% |

- Outliers: element peaks are 100x the tensor RMS in a few `ffn_down`/`ssm_out` tensors (`blk.2.ffn_down` 108x IQ4_NL, `blk.60.ffn_down` 95x, `blk.0.ffn_down` 92x), but the top 1% of input channels hold only
  1-2% of the energy and ~1-2% of the error in every big matrix: **no channel-outlier problem in the big matrices**, so no special outlier-channel kernel path is justified. (Only the tiny Q8_0 `ssm_alpha/beta` show 10-15x channel peaks.)
- Layer weights are uniform: residual-writer Frobenius norm 133.6-160.6 (median 138.3), no dead layer.
- Equal-bytes greedy re-allocation (bytes 16.44 -> 16.45 GiB): weight-noise energy -24.3% (245 tensors change: Q4_K->Q5_K for ffn_gate/attn_qkv/attn_gate, Q5_K->Q4_K for many ffn_up/ffn_down,
  Q6_K->Q5_K for ssm_out/attn_output). **Not recommended as-is:** it assumes every tensor matters equally, and the existing mix gives ffn_up/down 5.x bpw for a reason I cannot see without activations.
  It needs `llama-imatrix` weights and a KL/perplexity check at >=48K (script: `summarize_quant.py`, plan in `quant_27b.json` -> `alloc_tensor_plan`).
- Flash-Next BF16 tensors -> Q8_0 (error vs BF16, `bf16_requant.json`): hc_attn/ffn down/up 0.61-0.70%, router `ffn_gate_inp` 0.74% (max 0.95%), indexer 0.74-0.87%, ssm_alpha/beta 0.75-0.81%.

## 3. Bytes read per decode token (Flash-Next)

| part | GiB / token | note |
|---|---|---|
| routed experts (10/512 of 40 GiB) | 0.78 | the only part that can live in RAM |
| hyper-connection `hc_*` (BF16) | 1.20 | 4 matrices per layer, [10240x320] each |
| attention/ssm/shared-expert/output/router/indexer | ~2.4 | mixed IQ3/IQ4/Q4-Q6 + BF16 router 0.12 |
| `per_layer_token_embd` (26.8 GiB) | ~0 | hashed row gather (160 values per row) |

## Ranked engine changes (expected gain, evidence, cost)

| # | change | expected gain | confidence | test |
|---|---|---|---|---|
| 1 | **Measure miss layers per token and time per miss layer** (log `layers_with_miss`, per-split sync time) in `llama_moe_cache`; confirm or kill the "per-layer host round trip" explanation | decides items 2-3; no gain by itself | high that it is the right first step | one 49K Flash-Next job with the new counter, plus `LLAMA_MOE_CACHE_TRACE` on the same job for a long-context trace |
| 2 | **Cut host-visible miss layers**: decide residency on the device (slot map + ids stay on GPU; all-hit layers never leave the device; misses are batched across layers or served by async upload with next-layer lookahead using the l->l+1 table, recall@20 0.32 vs 0.24 static) | if sync-bound: tg toward the 25-30 tok/s the XeMaya reference reports; if not, nothing | medium | after #1 |
| 3 | **Set `PIN_FRAC` to 0-0.25 and seed LRU order from the request's own prefill routes** (not from `flashnext-0300-hot.tsv`) | hit 86.5% -> ~94% at equal bytes; speed gain small until #2 | high on hit rate, low on tg | one A/B arm: pin 0.0 vs 0.5 vs 0.9, 49K |
| 4 | **Load-time BF16 -> Q8_0 repack of `hc_*` (1.2 GiB), optionally router/indexer/ssm_alpha,beta** (no new GGUF file; engine converts at load like the existing reorder) | -0.6 GiB of 4.4 GiB per token = up to ~13% less weight traffic; real tg gain only once the expert path stops dominating (>=1-2%) | medium (error 0.6-0.7%, but hc/router are structural: needs a quality check, token parity will not hold) | KL on 48K prompt vs BF16, then tg |
| 5 | Long-context routing trace (48K code/doc prompt) and re-run `expert_usage.py` before any pruning/static-pin decision | avoids shipping a wrong hot list | high | piggyback on #1's job; converter `mct1_to_aect.py` is included |
| 6 | 27B imatrix + KL mixed-bit retune at equal bytes | possible quality gain, no speed | low | `llama-imatrix` job at 49K, then compare; low priority |
| 7 | `llama-layer-cos` run (one 49K prefill, ~2 min) -> choose layers to skip in draft/MTP passes | unknown until measured | low-medium | N5 build + 1 GPU job |

Dropped on the evidence: expert merging (orthogonal), expert pruning (needs long-context data; best case 1.8-2.6 GiB of 40), static global hot-pin as the main mechanism, outlier-channel special kernels, equal-bytes mixed-bit re-allocation without importance.

## How to re-run
```
V=/srv/noevia-models/b50-scratch/weights-venv/bin/python   # numpy + pyyaml, gguf-py from autoengine-live
$V tools/weights/gguf_inventory.py <gguf...>                                  # tensor classes, bytes
$V tools/weights/mct1_to_aect.py fn.mct fn.bin                                # engine trace (LLAMA_MOE_CACHE_TRACE) -> AECT0001
OUT=r.json $V tools/weights/expert_usage.py fn.bin <gguf...>                  # skew, co-activation, cache simulator, per-request pins
$V tools/weights/expert_weights.py r.json.cnt.npy expert_weights.json <gguf...>  # expert norm / pairwise cosine
$V tools/weights/quant_error.py TARGET.gguf REF.gguf out.shardK.jsonl --shard K/3 ; $V tools/weights/summarize_quant.py plan.json out.shard*.jsonl
$V tools/weights/bf16_requant.py out.json <gguf...>                           # BF16 -> Q8_0 error
```
`engine/llama/examples/layer-cos/` is NOT wired into `examples/CMakeLists.txt` and has never been compiled (no builds on MS02): add `add_subdirectory(layer-cos)`, build on the N5, run
`llama-layer-cos -m <gguf> -f <49K prompt> -b 1024 -ub 512 -ngl 99 --layer-cos-out out.json` through an evalq job.
