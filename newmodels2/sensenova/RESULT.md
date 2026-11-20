# B50 LAST ITEM: SenseNova-Loop-9B (2026-11-19, Opus agent)

## Built
- Engine branch `sensenova-loop` in ~/noevia-work/autoengine (worktree ~/noevia-work/wt/sensenova-loop, symlinked here as
  ./autoengine; n5run only accepts checkouts under wt/). Commits 12fa84c2 (arch port) + 0452c3ce (fused tensors, fast mHC).
  The autoengine repo has no git remote, so the branch is local only (same as kv-hotcold).
- Port: src/ of OpenSenseNova/llama.cpp 40de778 + 24ea7bb (arch sensenova_loop, loop/mHC GGUF keys, shared-weight loop
  layers, mHC routing, MTP via qwen35 graph_mtp). Plus the fork's fused attn_qkv_gate / ssm_beta_alpha loading, which
  our qwen35 lacked (first smoke 0587 failed on it: "blk.0.ssm_beta.weight not found"). Notes: engine/llama/SENSENOVA-LOOP.md.
- libllama only, g++ on the N5 (engine/build-sensenova-lib.sh), copy-only images on 5f60181-master:
  - autoengine-llama:5f60181-sensenova-a: fork graph as is.
  - autoengine-llama:5f60181-sensenova-b: + our stacked-delta mHC Sinkhorn (exact math; LLAMA_SENSENOVA_MHC_REF=1 = fork graph).
- Models (sha256 verified): /srv/noevia-models/candidates/hf-downloads/ladder-sensenova-loop-9b/SenseNova-Loop-9B-{Q4_K_M,Q8_0}.gguf.

## Measured (GPU1, Q4_K_M, ctx 8192, greedy, 160 tokens; evalq 0589a, mhc-ab/)
| arm | decode tok/s | prefill tok/s (short prompt) |
|---|---|---|
| fork graph (ref, image b + REF=1) | 6.3 | 67-72 |
| image a (fork graph) | 6.3 | 70-71 |
| fast mHC (image b) | 11.6 | 104-111 |
- Text: prompt 1 identical in all arms; prompt 2 diverges from the reference after ~50 tokens at a near-tie (float order), a == ref on both.
- The remaining cost is graph size: 56 executed layers + 96 mHC routes per token (~160 tiny ops each). Next speed idea: a fused
  ggml op for the route (needs a ggml/SYCL build, not libllama-only).

## Loop count
- Not exposed by the fork. loop.count (2, layers 4-27) is a GGUF key; block_count (57 = 56 executed + MTP), the per-layer
  recurrent array and the MTP block index are all written for that count. Loop 2 = the shipped files (the confs above).
  Loop 3 would need a rewritten GGUF (or engine support for re-indexing); not done.

## Queued (evalq)
- 0590 / 0591: GPU1 smoke Q4 / Q8 (est 30).
- 0592-0595: Q8 two cards (DEV=both, -sm layer, --fit on): smoke est 30, p1 est 180, timing est 30, ctx-131072 est 45.
- 0596-0599: Q4 two cards, same set.
- ctx jobs: header raised by hand to est=45 timeout=7200 idle=3600 (the plan assumed 1500 tok/s prefill).

## Failed and why
- 0587 (Q4 GPU1 smoke, image a before the fused-tensor port): load error, tensor blk.0.ssm_beta.weight not found. Fixed.
- 0589 (Q4 GPU1 smoke, image a): rc=124 idle_900s in svg_art, a long greedy SVG at 6.3 tok/s wrote nothing for 15 min.
  Setup limit, not a model verdict; mmlu_pro, gpqa, ifeval had passed (rc=0). Requeued as 0590 on image b with idle 3600.
- 0588 (Q8 GPU1 smoke, image a): moved held -> cancelled unrun (superseded by 0591 on image b).
- 0590 (Q4 GPU1 smoke, image b, 11.5 tok/s): mmlu_pro, gpqa, ifeval rc=0; then svg_art never finished. HARNESS FINDING: the
  inspect openai-api client read timeout defaults to 600 s (checked: get_model(...).api.client.timeout read=600);
  run-model's --timeout 2400 does not reach it. A greedy svg_art answer runs to the 8192-token cap (~12 min at 11.6 tok/s),
  so the client cancelled every request at exactly 600 s (~7000 tokens) and retried, over and over, until the 3600 s job
  timeout. Any model under ~13.6 tok/s hits this on svg_art (likely also behind earlier slow-model svg timeouts, e.g. 27B).
  Fixed for the SenseNova confs only: EXTRA_INSPECT="${EXTRA_INSPECT:-} -M client_timeout=2400" (verified the provider takes it).
  Harness-wide fix (evals/run-model.sh, add -M client_timeout=$REQ_TIMEOUT) is the evals owner's call; not touched here.
- Queued smoke/p1 headers raised by hand (new file + mv): smokes 0591/0592/0596 est=60 timeout=7200; p1 0593 est=240, 0597 est=200.
