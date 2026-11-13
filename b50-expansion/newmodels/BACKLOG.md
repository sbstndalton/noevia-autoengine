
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

## PHASE 2/3: Qwen3.8-27B dense speed (b50-dense, li42 closed by li46 at 26.1 t/s @4K / 27.2 short)
Accepted config (0310, already both planners' default, parity checked 2026-11-13T10:45Z): autoengine-llama:b303b74-b50, `-sm tensor`,
env GGML_SYCL_DEV2DEV_MEMCPY=2 + SYCL_ENABLE_DEFAULT_CONTEXTS=0, `--spec-type draft-mtp --spec-draft-n-max 3`, -ub 1024 -b 2048 -fa on,
f16 KV. Reduced P1 mean 74.3 vs 73.6 reference (b50-sonnet 10:15Z). Notes, plans and scripts: agents/b50-dense.STATE.md, agents/b50-dense-runs/.
- **Bandwidth ceiling.** A target pass reads 16.58 GB of V3.1 weights (17.65 GB file, minus token_embd 0.72 and the MTP block 0.35). Under
  tensor split that is 8.3 GB per card, 37 ms at 224 GB/s. One MTP draft step reads 0.35 GB of MTP block plus the 1.04 GB Q6_K head, split
  across the cards: ~3 ms. KV at 4K is negligible (0.6 ms). n=3 round ceiling ≈ 47 ms → **~50 t/s at mean length 2.3, ~60 t/s at 2.8 (4K
  text)**. Measured: ~112 ms per round at 4K (d00: 25.2 t/s, mean length 2.82), so we sit at ~42 % of the roofline. Each extra draft step
  costs ~11 ms per round (roofline 3); the target round extrapolated to n=0 is ~77 ms (roofline 37). The gap is per-graph overhead
  (≈129 allreduce host waits per pass, kernel launch latency, CPU sampling), not bandwidth.
- **MTP n (V3.1, judged @4K):** n=3 25.2 @4K / 21.3 bench (mean length 2.82 / 2.34); n=2 23.9 @4K / 22.0 bench (2.42 / 2.16) → n=3 stays.
  Not run (stopped by li46): n=4, n=1, `--spec-draft-p-min 0.75` (default p_min is 0, so the head always drafts n_max; upstream #32058 uses
  n=5 with p_min 0.75 on 27B), `draft-mtp,ngram-mod` (ngram first, MTP fallback; native multi-impl, no code).
- **IQ4_XS / IQ4_NL generic-MMVQ gap:** ~3.2 GB of the 16.6 GB per pass (~19 %) is IQ4_XS/IQ4_NL, which is not in
  `ggml_sycl_supports_reorder_mmvq` (ggml-sycl.cpp:4447), so it runs the AoS MMVQ (the analogous Q4_0 MoE path measured ~52 GB/s before the
  008b reorder). No MIT/Apache SYCL IQ4 reorder exists upstream or in vendor/ (XeStrata xe/iq_kernels.cpp is LGPL). Measure first with
  `test-backend-ops perf -b SYCL0 -o MUL_MAT -p 'type_a=(q4_K|q5_K|iq4_xs|iq4_nl),type_b=f32,m=4096,n=(1|2|4|8),k=14336'` (script in
  agents/b50-dense-runs/d03-diag.sh). If IQ4_XS is far below Q5_K, the fix is a new IQ4_XS reorder kernel (copy of the Q4_K pattern): needs
  the lead's OK (new kernel).
- **Trimmed MTP head under tensor split (017a assert):** fixed on branch dense@76dd377 (src/llama-model.cpp: under SPLIT_MODE_TENSOR read the
  row-split head whole and copy the prefix; the trim is MIRRORED). **Not compiled or run yet.** Expected gain is small (~0.5 ms per draft
  step). Plan d02a in state/iterations.
- **Device-side allreduce interlock:** env switch GGML_SYCL_COMM_DEVICE_WAIT (default 0) on dense@0852d95. It selects the upstream `#else`
  branch in ggml_sycl_comm_exchange_fast (shared context only; test with SYCL_ENABLE_DEFAULT_CONTEXTS=1 + SYCL_UR_USE_LEVEL_ZERO_V2=0, since the
  fast path aborts on the v2 adapter; L0 event leak level-zero#556). **Not compiled or run.** b50-link asked to keep it as an A/B lever next to
  GGML_SYCL_B50LINK. Diagnostic script: d03-diag.sh.
- **Build note:** the dense build (evalq 0042-0410) failed in cmake (`add_subdirectory(vendor)`): engine/llama/vendor/ is git-ignored, so a
  fresh worktree lacks it. Copy engine/llama/vendor/ from the master checkout first. Recipe (build dir deleted at wrap-up): cp -a
  master engine/llama/build-ae to /srv/noevia-models/<owner>/build-ae, copy master source mtimes onto identical files (incremental), then
  agents/b50-dense-runs/build.sh SHA (mounts it at /work/src/build-ae).
- **DFlash2:** runtime supported in our tree (dflash.cpp selector :665, conv :608, loader :189-210; speculative.cpp is_dflash2 :1010). GGUF
  converted by b50-sonnet: candidates/hf-downloads/qwen3.8-27b-dflash2/Qwen3.8-27B-DFlash2-BF16.gguf (3.86 GB). **A/B not run** (plan d05a:
  draft-dflash n_max 7, vs d00). Per the drafter README, Qwen3.8's built-in MTP at 7 tokens gets 90 % of DFlash2's acceptance (3.7-5.0 vs
  4.1-5.5), and one DFlash2 round reads 3.6 GB bf16, so the expected gain on B50 is small unless the drafter is quantised (Q8_0 1.9 GB).
- **Runtime env A/B not run:** GGML_SYCL_ENABLE_GRAPH=1 (default 0), UR v1 vs v2 adapter, UR_L0_USE_IMMEDIATE_COMMANDLISTS=0/1 (d03-diag.sh).
