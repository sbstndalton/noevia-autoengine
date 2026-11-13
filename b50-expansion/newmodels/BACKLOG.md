
## PHASE 2 (li33, owner link via the B50 manager; NO download or test now: li31/li32 scope holds)
**Nemotron 3.5 Bolt 74B-A9B "24GB"** (research.nvidia.com/labs/nemotron/Nemotron-3.5-Bolt-24GB/, 2026-10-15). Facts from the page, unverified on our hardware:
- 74B total / 9B active, hybrid Mamba-Transformer MoE, compressed from Nemotron 3.5 Super VL (120B/12B, top-K 22 -> 9) via Star Elastic; fits 24 GB; NVIDIA claims >= 80 t/s decode.
- Quantization-aware distillation: expert FC1/FC2 IQ2_XXS (2.0625 bpw), Mamba linear NVFP4, lm_head/embeddings/attention/latent MoE Q8_0.
- NVIDIA's llama.cpp numbers (Windows ARM laptop): 83.99 t/s vs Qwen3.6-35B-A3B Q4_K_M+MTP 96.6, Gemma4-26B-A4B Q4_K_M+MTP 100.6, Qwen3.8-27B Q4_K_M+DFlash 28.3. Claims #1 PinchBench, #2 WebArena, #2 BrowseComp at similar size.
- Drafter: LiLiCorr 1.13B, mean acceptance length 4.68 greedy / 4.25 sampled (7 drafted tokens).
- GGUFs published by NVIDIA (not Unsloth): `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF`, drafter `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr-GGUF`. Licence/sampling not on the page: run model-intake (HF cards) first.
- Our current nemotron-bolt-74b is UD-Q4_K_XL (P1 80.7 @ 16.8 t/s, provisional). Likely winner for the Nemotron slot and a test of draft-head support on a hybrid-Mamba MoE (our earlier "no draft head, skipped" note for Bolt-74B is superseded by this drafter).
- Plan when released: download both (approval needed), intake, speed4k with/without LiLiCorr (3 draft lengths), P1 once, compare with the UD-Q4_K_XL row.

**hard_code** (li29, evals 3a840c4 + c76ea0f): ready, not yet run on a model. Group N (`evalq model <name> hard_code`). 20 synthetic stdin problems + 5 repo-fix diffs, pass@1 by kind; sandbox scorer verified with reference answers (25/25). Runtime unmeasured: 25 generations plus sandbox runs; first model run sets it. Owner intent: decide the coding winner now that humaneval/mbpp are saturated (90–94).
