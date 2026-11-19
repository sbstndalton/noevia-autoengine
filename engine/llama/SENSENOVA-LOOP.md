# SenseNova Loop arch (sensenova_loop), ported from OpenSenseNova/llama.cpp

- Source: https://github.com/OpenSenseNova/llama.cpp commits 40de778 (arch) + 24ea7bb (MTP), MIT, on upstream 9214bdb.
- Ported: src/ only (arch enum + names, loop/mHC hparams and GGUF keys, graph-node budget, hybrid memory filters,
  rope type, model-saver keys, quant exclusion of hc_* routers, qwen35 graph split into graph_base + graph so the
  loop graph reuses its layer builders, layer_tensor_sources for shared-weight loop visits, models/sensenova-loop.cpp).
  Not ported: conversion/, gguf-py/, docs/, tests/ (we only load the published GGUFs).
- Local changes vs the fork: graph_max_nodes keeps our n_tokens*40 floor (our signature takes n_tokens).
- Loop count: GGUF key sensenova_loop.loop.count (published files: 2, layers 4-27). block_count, the per-layer
  recurrent array and the MTP block index are written for that count, so there is no runtime loop-count switch.
- Build: engine/build-sensenova-lib.sh (libllama only, g++ on the N5) -> image autoengine-llama:5f60181-sensenova-a
  (engine/images/sensenova.Dockerfile, copy-only on 5f60181-master).
- Fused tensors: the published GGUFs store blk.N.attn_qkv_gate ([qkv | z]) and blk.N.ssm_beta_alpha ([beta | alpha]).
  Our qwen35 loader only knew the split tensors; the fork's fused-load and fused-split paths are ported into
  models/qwen35.cpp (split tensors still load as before).
- AE (ours, not in the fork): the mHC 2x2 log-domain Sinkhorn runs on stacked pair deltas, 4 ops per half-step for
  both pairs instead of 12 (about 160 graph nodes per route instead of 484; 96 routes per token). Exact in real
  arithmetic (Python check: max abs diff 1.7e-16 over 60K random cases). LLAMA_SENSENOVA_MHC_REF=1 builds the
  fork's graph for A/B. Image autoengine-llama:5f60181-sensenova-b.
- MTP (draft-mtp, the GGUF's builtin nextn block 56): the fork's two MTP hunks were already ported. Ours on top
  (not in the fork): LLM_ARCH_SENSENOVA_LOOP in llm_arch_supports_rs_rollback, so draft-mtp keeps in-graph recurrent
  snapshots (n_rs_seq = n-max) instead of a host checkpoint per step plus restore-and-replay on every rejected draft.
  Image autoengine-llama:5f60181-sensenova-c. A/B: agents/newmodels2/sensenova-mtp/RESULT.md.
