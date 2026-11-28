# Branch / worktree hygiene (b50-sonnet-modern, 2026-11-13, master 93633a6)

Read-only review. Nothing merged, rebased or deleted.

## b50link (9 ahead, tip 4117617) - SUPERSEDED
- `git cherry` shows 9 "unique" patch-ids, but the content is already in master: master's `rust/b50-link/**` is identical to b50link's apart from a README that only master has. It arrived through b50link-ring (merge 80926a3) plus 0e89020; the feature gating (default = ring only, trace/relay opt-in) is in master's Cargo.toml.
- The ggml-sycl diff against master is only b50link's older base, not unique work.
- Verdict: nothing to merge. Safe to delete the branch and worktree once agent-autoengine agrees (owner of the b50-link line should confirm).
- Merge conflicts: none (clean).

## cache (39 ahead, 38 unique, tip 2bbc72c) - USEFUL, NOT IN MASTER
- Unique: `rust/expert-cache` crate (trace C ABI, simulator, aec-analyze, ranking), `tools/cache-gate.py`, `tools/cache-profile.py`, the AE_EXPERT_TRACE sink hook, AE_PREFETCH_HINT=nextmix and AE_RAM_HALF_LIFE hooks (qwen4exp, llama-context, expert-cache.h), research/expert-cache*, DESIGN section 10, ITERATIONS rows (0300-0309), and the 0309 result: GPU tier sizing to the 1.5 GiB/card margin (+3.8 % bench, quality pass).
- Master only has the later "ITERATIONS: nextmix withdrawn" note, with no code.
- Size: 79 files, but about 131k added lines are mostly state/trace data (state/*). Merge code, tools, research and docs; consider leaving the large state dumps out.
- Conflicts: ITERATIONS.md (content, both sides appended; resolve by keeping both). Nothing else.
- Verdict: merge request sent to autoengine.

## dense (4 ahead, 2 unique, tip 2f4c681) - PARTLY USEFUL
- 2f4c681 (27B dense bench slot on the V3.1 GGUF) and the merge f8dffb9 are already in master as dense-v31 (9b14b1f is an ancestor of master).
- Unique and not in master:
  - 76dd377 engine/llama: trimmed MTP head works under tensor split (llama-model.cpp)
  - 0852d95 ggml-sycl: GGML_SYCL_COMM_DEVICE_WAIT switch for the tensor-split allreduce interlock (default off; not found anywhere in master)
- Conflicts: engine/llama/AE-PORTS.md (content). A cherry-pick of the two commits is the cleanest way in, since a branch merge would also pull the already-merged V3.1 commit.
- Verdict: merge request sent to autoengine (cherry-pick the two commits).

## Merged worktrees
Checked 2026-11-13T20:57Z, after a 20 min objection window in autoengine's inbox (no objection). Removed with plain `git worktree remove` (no --force); all branches kept:
dense-v31, mbest, opcheck, plan3, quick, rsport, ssdport, vbatch, verify (all merged into master, clean, no process inside, untouched 3-16 h) and vbsnap (detached HEAD bf05bb7, an ancestor of master).
Kept: link (7 dirty files, active), hotx (touched about 90 min before the check), b50link, cache and dense (unmerged).
Remaining worktrees: master, b50link, cache, dense, hotx, link.
