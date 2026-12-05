# Dead ends

Rejected work. Each entry gives what was tried, why it was dropped and where the code still is. Branches listed here are
deleted. Their last commit is kept as the tag `archive/<branch>`, so `git checkout archive/<branch>` brings the work back.

## 2026-12-05 merge sweep (noevia#3584, owner order "every branch to main, except work tossed out")

### r2-mtpmerge (tag archive/r2-mtpmerge @ ecd3d64e)
- **What:** `LLAMA_MTP_MERGED_CATCHUP=1` merges the MTP catch-up decode with draft step 1, so a spec round runs 2 draft
  decodes instead of 3 (qwen35 MTP).
- **Why dropped:** job 0563 (ITERATIONS.md 2026-11-14T17:02Z), 27B frozen config.
  - Draft decodes per pass fell from 2.99 to 2.005 as designed, but pass time did not change (87.17 -> 87.42 ms prose).
    The saved decode is worth ≤ 0.3 ms, not the 1.9-3.0 ms estimate.
  - The identity gate failed: greedy 3x512 diverged.
  - Acceptance fell (prose 0.607 -> 0.498) because of a masked-batch bug. The fix (ecd3d64) was never built.
  - The 27B model it targeted was deleted on 2026-12-05.
- **Revisit only if:** a profile on Qwen4 MTP shows the catch-up decode costing more than 1 ms per pass.

### q6k (tag archive/q6k @ 1cbe7a10)
- **What:** `GGML_SYCL_Q6K_NCOLS` (Q6_K multi-column mat-vec that shares weights across columns, default off), plus
  opt-in test-backend-ops cases at Qwen3.8-27B shapes.
- **Why dropped:** the premise check (ITERATIONS.md 2026-11-14T04:27Z, 0511 per-op profile) found Q6_K's 3-row calls
  already run at about 1-row cost. The most it can save is ~0.14 ms per verify pass (all types together ~4 ms of the
  ~19 ms 1->3-row cost). It was never measured on a GPU, and the 27B shapes it targets are gone (model deleted
  2026-12-05).
- **Revisit only if:** a Q6_K-heavy model shows Q6_K mat-vec above 1 ms per pass in a per-op profile.

### sensenova-loop (tag archive/sensenova-loop @ 82641a3a)
- **What:** the SenseNova Loop architecture (`sensenova_loop`), ported from OpenSenseNova/llama.cpp 24ea7bb. It includes
  fused qkv_gate/beta_alpha, stacked-delta mHC Sinkhorn and recurrent-state rollback for MTP.
- **Why dropped:** no SenseNova model is on MS02 or in models.ini. It was never served, benched or gated, and merging it
  needs conflict work in 5 core files (llama-arch/context/model, models.h, qwen35.cpp).
- **Revisit only if:** the owner wants a SenseNova Loop model. Port it again from the then-current upstream rather than
  rebasing this branch.

### r3-27bfuse (tag archive/r3-27bfuse @ e2a4fbba)
- **What:** small-launch fusions for the 27B behind default-off switches (ggml-sycl common/gdn/norm, llama-graph), plus a
  GPU-pass harness.
- **Why dropped:** paused before its GPU pass (lead STOP li96, 2026-11-15) and never measured. It targets the
  Qwen3.8-27B graph, and that model was deleted on 2026-12-05. Merging it would need SYCL-kernel conflict work in 7 files
  for unmeasured code.
- **Revisit only if:** a Qwen4 per-op profile shows the same small-launch overhead. Then re-derive the fusions for the
  Qwen4 graph (and get a Neon/Opus review of the kernel change).

## Found during the sweep (not a dead end, a gap)
- `engine/llama/vendor/` (cpp-httplib, nlohmann, miniaudio, hash) is not in this repo, but `engine/llama/CMakeLists.txt`
  calls `add_subdirectory(vendor)`. A fresh clone of master cannot configure.
  - The 2026-12-05 compile check borrowed `vendor/` from the llama-cpp-upstream worktree (v1.1.1).
  - Fixed in the next commit: `engine/llama/vendor/` from upstream 2ea87a5b7 (the ae-sync-v1.1.1 base), and `.gitignore` re-includes it (its root `vendor/` rule had hidden it).
