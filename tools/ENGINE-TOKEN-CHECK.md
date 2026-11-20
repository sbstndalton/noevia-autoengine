# Check greedy output across engine builds

Use `engine-token-check.py` with scratch llama-server instances started by evalq. Each engine should use the same GGUF, context size, chat or raw completion mode, and sampling defaults. The tool sends raw completion prompts through native `/completion` and requests the server's emitted token IDs. It samples at temperature zero with a fixed seed and disables prompt reuse. It can also generate identical fixed-length prompt token arrays from a corpus.

    python3 tools/engine-token-check.py capture --port 18095 --label baseline --out a.json
    python3 tools/engine-token-check.py capture --port 18095 --label candidate --out b.json
    python3 tools/engine-token-check.py compare a.json b.json

Run capture inside each evalq job while its scratch server is healthy. After each capture, let evalq clean up the scratch server before the next arm starts. To check MTP, collect the plain greedy dump, then start the same configuration with the MTP head and the desired draft depth.

    python3 tools/engine-token-check.py capture --port 18095 --label draft-mtp --out mtp.json --require-draft
    python3 tools/engine-token-check.py compare a.json mtp.json --spec

`--spec` checks that only the candidate drafted and that it did so for every prompt. Comparison exits 0 when each emitted token ID agrees, 1 for a token mismatch, or 2 for invalid input or an API error. A mismatch shows the first differing token and lengths. Captures contain SHA-256 hashes of compact JSON token arrays and of the ordered suite. They check sampled tokens on these prompts. Logit bits, KL divergence, and model quality need independent tests.

For timings add `--corpus <text-path> --sizes 49152 --runs 3 --idle 3` to every capture in the comparison. Use a server context of at least 57,344 for 49,152-token prompts. Raise it before adding deeper sizes. Every measured request contains at least 49,152 native input tokens. The tool reads the engine's prefill/decode timing from the same responses. Run arms in alternating or ABBA order with the same model, prompt corpus, cap and device guard. Report mismatches separately from throughput.
