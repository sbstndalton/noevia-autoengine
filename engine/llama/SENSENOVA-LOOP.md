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
