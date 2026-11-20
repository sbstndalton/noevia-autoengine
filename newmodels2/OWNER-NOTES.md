## 2026-11-15 owner notes (B50 manager)
- Goal: run fast WITHOUT dropping to low quality. Rank speed only among quants that keep quality.
- If a 4-bit (fp4) variant is needed, try MXFP4 (llama.cpp MXFP4 / unsloth MXFP4 files) as the 4-bit candidate; check our SYCL/Vulkan images support the MXFP4 type and compare quality (KL / smoke) against UD-Q4_K_XL before trusting it.
- Run the benchmark matrix as scripts through evalq (reuse research/r1prof and existing drivers); new tooling in Rust.

## 2026-11-15 inspiration from github.com/jundot/omlx (Mac MLX server; ideas only, nothing to copy)
1. Tiered KV cache, hot RAM + cold SSD, prefix blocks restored after a context change or restart instead of re-prefilled. B50 analogue: llama.cpp prompt cache / slot save (--cache-ram, --slot-save-path) and our 27B conversation-state path (31K state 16.5 s -> 0.9 s, off by default). Candidate "stage 7": measure first-token with a warm prefix cache on the winners (E4B, 27B), long shared system prompts, and after a model swap.
2. Prefill accelerator: run the first layers of long prompts on a helper. Analogue already built: P2 SYCL gemma-4-E4B (14K first token 189 s -> 4.8 s).
3. Model pinning, per-model idle TTL, LRU eviction: check the production router options (--models-max, idle unload) and keep gemma-4-E4B pinned.
4. Per-model profiles exposed as model:profile (thinking vs non-thinking, sampling) with no reload: useful for Noevia roles.
5. SSE keep-alive during long prefill so clients do not time out (our Vulkan 14K first token is 189 s).
6. KV compression (4/8-bit): only with a quality check; our rule stays f16 KV unless context needs q8_0.
7. One-click benchmark that includes a partial prefix-cache-hit test: add that case to our matrix.
