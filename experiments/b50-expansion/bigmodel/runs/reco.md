- **Use it ("let it be"):** Ornith-1.5-122B UD-Q3_K_XL with the launch command above.
  - It is the smartest model that runs usably on MS02.
  - Speed: 10-15 t/s decode, 250-300 t/s prefill, f16 KV, 32K context measured. It should go well beyond 32K,
    since KV costs only ~30 KB/token, but that was not tested.
  - It is the clear quality step over Qwen3.6-35B-A3B on knowledge and reasoning, and it passed the agentic
    coding, browsing and computer-use tasks.
  - Costs: it needs both B50s to itself, a 31 GB RAM tier and ~60 GB of NVMe. It is ~4x slower than Qwen3.6
    (44 t/s, 800 t/s prefill).
- **Suggested role:** keep Qwen3.6-35B-A3B as the fast default and offer Ornith as a "deep" model for hard or
  agentic tasks. They cannot be loaded at the same time.
  - The model-manager switch is the owner's call; nothing in production was touched.
  - Load Ornith with `--no-warmup`. Expect the first request to run at ~6 t/s while the page cache warms.
- **Dense:** Qwen3.8-27B Q6_K_XL + MTP (25-33 t/s) showed no measurable gain over Qwen3.6-35B-A3B in these small
  evals. Use it only for its vision/MTP features, or after a larger eval.
- **Not worth it on this box:**
  - Ornith Q4_K_XL: ~7 t/s, NVMe-bound.
  - Any 280B+ MoE: 5-12 GB of expert reads per token, i.e. ~1-2 t/s.
  - The prefetch patch: no gain.
  - More RAM would change this: with ~64 GB of RAM tier, Q4_K_XL fits and should run at ~12-14 t/s.
- **Not done:**
  - Needle tests at 32K/128K.
  - Group D for the dense model and a full D for the reference (only smoke n=2-3 exists).
  - Measured KLD of Q3_K_XL vs Q4_K_XL.
  - Larger eval samples.
