# halogen-flash-server (peonist-ai): notes for our engine

Source: https://github.com/peonist-ai/halogen-flash-server (owner link, 2026-11-18). Read 2026-11-18.

## What it is
- A closed, proprietary engine binary under the halogen EULA, shipped as a container. The repo holds only docs, deploy files and tools; the kernels are not published. **Ideas only: no code to copy.**
- One GPU and one model family: Qwen3.8-Flash-Next on AMD Strix Halo (Ryzen AI Max+ 395, 128 GB unified memory, about 85 W). Small models run on the NPU. One port serves the OpenAI and Anthropic APIs.
- Published numbers (0.20.6, defaults, greedy, thinking off):
  - decode 93 tok/s on code and 67 on prose;
  - prefill 1,961 / 1,870 / 1,793 tok/s at 8K / 32K / 131K;
  - an agent turn at 30-96K context takes 2.6 s, with the first token at 1.2 s;
  - a cold 34K first turn takes 19 s.
- Flash-Next runs at 4.16 bpw (5.25 bpw counting an FP8 n-gram lookup table in the checkpoint). It can also open llama.cpp GGUFs (for example unsloth UD-IQ4_XS) directly.
- A Flint preview image: RecursiveSI's int4 weights (about 21 GB); speculation is opt-in and greedy-only.

## Ideas worth taking (our engine: llama.cpp core plus our mods, SYCL, 2x B50)
1. **Byte-identical speculation, gated on every build.** At temperature 0, MTP and other drafting emit exactly the serial greedy tokens. Batching beside other requests is also identical to running alone, and exact prompt-cache hits match a cold run. Ours is NOT identical: MTP at depth 2-3 changes the text (jobs 0445, 0473, 0479, 0484). The cause is that the verify batch's numerics differ from single-token decode. Making the verify path batch-invariant would turn our measured +60% MTP gain on gemma-4-E4B QAT, Qwen3.5-9B and Qwen3.5-4B into a free speed-up, with no MTP quality step needed. **Highest value.**
2. **Prompt-lookup drafting as a second draft source.** Drafts are taken from the request's own text (n-grams), used when one conversation is generating alone. That is how they reach 116 tok/s when editing code and 80 tok/s on tool calls. It matters for Noevia's agent and tool turns. Check what upstream llama.cpp speculative types already offer (ngram/lookup) before writing our own.
3. **Agent-turn latency as the headline benchmark.** A real coding-agent session replays the full conversation plus 800-3,000-token tool results, timed on the client side (request to last byte) at 30-96K context. This is exactly Noevia's workload. Add it to our harness next to timing/ctx.
4. **Prompt cache modes:**
   - exact (byte-identical) or fast session-prefix reuse;
   - a disk prompt cache that survives restarts;
   - one shared KV pool for several conversations;
   - sessions that can be kept, forked and joined.

   This matches our oMLX two-tier cache idea (OMLX-NOTES.md) and is what makes deep turns fast.
5. **Attention budget (sparse block selection) for long context**, with an indexer budget knob. Their needle battery found the two misses came from the budget. Relevant to Flash-Next at 128K-1M.
6. **Small models on the NPU.** LFM3-1.7B in several formats runs on the NPU beside the GPU model. MS02's Core Ultra 9 285HX has an Intel NPU (the intel_vpu driver is loaded). Routing and classifier models (LFM3-1.7B) could run there via OpenVINO, freeing GPU memory. Fits [[project_non_chat_models_off_server]] and OpenArc (OPENARC-NOTES.md).
7. **Quality reporting style:**
   - token-for-token against transformers goldens;
   - each tensor family checked against its own BF16 ceiling;
   - a needle battery (3 needles x 5 positions x 2 corpora x 5 depths, exact-string continuation);
   - the engine's own error measured apart from quantisation error.

   Worth copying for our scorecard.
8. **Use of the hardware:** the engine wants host RAM, not dedicated VRAM; they set the BIOS UMA carve-out to its minimum. It also documents the host settings the numbers were measured on.

## Reference numbers to beat on our hardware
Flash-Next on our Strata port: 27-40 tok/s decode on both B50s (XESTRATA-GATE.md). halogen on Strix Halo: 93 tok/s on code. Their Flint and Flash-Next numbers set the target for the flagship tier.
