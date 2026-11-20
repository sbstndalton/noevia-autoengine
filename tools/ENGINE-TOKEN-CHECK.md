# Check greedy output across engine builds

Use `engine-token-check.py` with scratch llama-server instances started by evalq. Each engine should use the same GGUF, context size, chat or raw completion mode, and sampling defaults. The tool sends raw completion prompts through native `/completion` and requests the server's emitted token IDs. It samples at temperature zero with a fixed seed and disables prompt reuse. It generates identical fixed-length native prompt token arrays from a required corpus.

    python3 tools/engine-token-check.py capture --port 18095 --label baseline --corpus corpus.txt --out a.json
    python3 tools/engine-token-check.py capture --port 18095 --label candidate --corpus corpus.txt --out b.json
    python3 tools/engine-token-check.py compare a.json b.json

Run capture inside each evalq job while its scratch server is healthy. After each capture, let evalq clean up the scratch server before the next arm starts. To check MTP, collect the plain greedy dump, then start the same configuration with the MTP head and the desired draft depth.

    python3 tools/engine-token-check.py capture --port 18095 --label draft-mtp --corpus corpus.txt --out mtp.json --require-draft
    python3 tools/engine-token-check.py compare a.json mtp.json --spec

`--spec` checks that only the candidate drafted and that it did so for every prompt. Comparison exits 0 when each emitted token ID agrees, 1 for a token mismatch, or 2 for invalid input or an API error. A mismatch shows the first differing token and lengths. Captures contain SHA-256 hashes of compact JSON token arrays and of the ordered suite. They check sampled tokens on these prompts. Logit bits, KL divergence, and model quality need independent tests.

The default capture uses three 49,152-token prompts. For timings set the same `--sizes`, `--runs`, and `--idle` across arms. Use a server context of at least 57,344 for 49,152-token prompts. Raise it before adding deeper sizes. Every measured request contains at least 49,152 native input tokens. The tool reads the engine's prefill/decode timing from the same responses. Run arms in alternating or ABBA order with the same model, prompt corpus, cap and device guard. Report mismatches separately from throughput.

## Qwen35 tensor-parallel diagnosis

Use `GGML_META_TRACE=1` for sampled rows around each two-GPU reduction and `GGML_META_TRACE_SUBGRAPH=N` to capture individual operations inside a chosen subgraph. `LLAMA_TRACE_TARGET_LOGITS=1` hashes full target logit rows when the server reads them. These traces synchronize GPU work and can split fused operations, so turn them off for timing.

`GGML_SYCL_DNN_DETERMINISTIC=1` requests deterministic oneDNN matmul primitives. `LLAMA_QWEN35_ALIGN_PREFILL_FFN=1` makes plain Qwen35 evaluate the final FFN at full microbatch width before gathering the requested output rows. Both are opt-in. Verify greedy token IDs across fresh starts and across plain and MTP runs before relying on a configuration.

`GGML_SYCL_XMX_FIXED_DECODE_TILE=1` requests a shared four-column XMX tile for small decode batches on eligible quantized weights. Treat this as a probe of batch-width effects.
