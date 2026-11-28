# noevia-autoengine branch audit (2026-11-24)

Backup first: `git clone --mirror` + `git bundle create --all` (verified OK), copied to
`ms02:/srv/noevia-models/b50-scratch/branch-audit/autoengine-all.bundle` (129 MB, all 70 branches + tags).
Restore any branch: `git clone autoengine-all.bundle x && git -C x checkout <branch>`.
Category B branches also have a pushed annotated tag `archive/<branch>` at their old tip.
Champion line: speed-ideas-5 @ 37c4052d. "uniq m/s5" = commits not reachable from master / speed-ideas-5 (rev-list).
noevia-b50-ladder: `main` only (d4402804); nothing to do.

Result: 70 -> 27 branches. Deleted A: 31, deleted B+tag: 12, kept: 23 (incl. 4 protected), ask-owner: 4.

## Deleted, category A (tip is an ancestor of master or speed-ideas-5; nothing lost)
| branch | last commit | uniq m/s5 | note |
|---|---|---|---|
| b50-linkstall | 11-14 b50-link xchg review fixes | 0/0 | merged |
| b50link-ring | 11-13 ship libb50link.so | 0/0 | merged |
| b50live2 | 11-14 live_run restore fix | 0/0 | merged |
| dense-v31 | 11-13 27B dense slot V3.1 | 0/0 | merged |
| expredict | 11-14 rust/expert-predict | 0/0 | merged |
| hotx | 11-13 HOTX.md | 0/0 | merged |
| iq4reorder | 11-14 fused-gemm IQ4 reorder | 0/0 | merged (+11.3 % 27B, GGML_SYCL_IQ4_REORDER in s5) |
| mbest, opcheck, plan3, quick, verify, vbatch, ssdport, rsport, trimts, xfix | 11-13/14 | 0/0 | merged |
| r1-flagsweep-27b, r1-prefill-xchg, r2-audits, r2-hygiene, r2-topkmask, r5-planctx, r5-timeline | 11-14 | 0/0 | merged |
| r1-flagsweep-fn | 11-15 revert MTP_DRAFT_VOCAB trim | 0/42 | in master |
| r1-sparsefa | 11-15 0621 @64K mr4 +21.3 % | 0/7 | in master; **ported**: GGML_SYCL_SPARSE_FA(_MAX_ROWS) in s5 fattn-sparse.cpp, ggml-sycl.cpp |
| r3-fnlayout | 11-15 rules -ts 42,7 + draft SYCL0 | 0/5 | in master; **superseded**: later D25 (25j, 262K f16) measured draft on SYCL0 = DROP, keep SYCL1 |
| r3-statepath | 11-15 cache-check phase f | 0/6 | in master; GGML_SYCL_GET_2D / --ctx-checkpoint-tail (default off) are NOT in s5 (unmeasured, low value) |
| speed-ideas, speed-ideas-2, speed-ideas-3 | 11-20 | 10/0, 11/0, 21/0 | ancestors of speed-ideas-5 |

## Deleted, category B (tag archive/<branch> pushed first)
| branch | last commit | uniq m/s5 | evidence |
|---|---|---|---|
| b50link | 11-13 feature-gate crate | 9/9 | superseded: BRANCHES.md (content identical to master's rust/b50-link); b50link in 81 s5 files |
| bf16nc | 11-14 F8 supports_op, BF16 ncols | 2/2 | ported: GGML_SYCL_BF16_NCOLS in s5 dmmv.cpp/ggml-sycl.cpp |
| bf16det | 11-14 FA-KERNEL log | 5/5 | ported: BF16_NCOLS, DNN_DETERMINISTIC (gemm.hpp), [FA-KERNEL] in s5 |
| r5-rowinv-probe | 11-14 probe merge | 8/8 | probe of bf16det + r5-rowinv + timeline; real work kept on r5-rowinv / in s5 |
| iq4glu | 11-14 fused gate+up IQ4_XS | 1/1 | measured NEUTRAL +1.9 % (ITERATIONS 0551); fused glu path in s5 mmvq.cpp |
| r1-kv-once | 11-14 FA_GQA_PAD | 4/4 | measured DROPPED (ITERATIONS 2026-11-14T13:23Z) |
| r2-fnalias | 11-14 0564 ab2 | 7/7 | measured DROPPED, gate fails (ITERATIONS 17:45Z) |
| r4-cpumoe | 11-14 CPU MMID multirow | 1/1 | ported: GGML_CPU_MMID_MULTIROW in s5 ggml-cpu |
| r3-mmidq2 | 11-15 paused | 5/5 | ported: GGML_SYCL_MMID_Q2_0 in s5 common.hpp/ggml-sycl.cpp |
| b50-prefetch | 11-14 dn1 -15 % | 17/17 | measured: DNN=0 -15 % not shipped, pf1r neutral; DNN_DETERMINISTIC ported |
| b50-ssd | 11-14 stripe report | 5/5 | measured FAIL: 5.49 < 6 GB/s gate, cold replay -14 % (QLC root disk) |
| b50-opus-s0 | 11-14 S0-G0 FAIL | 1/1 | measured FAIL (research/S0-G0.md, kept in tag) |

## Kept
| branch | last | uniq m/s5 | status | decision |
|---|---|---|---|---|
| master | 11-18 | 0/56 | protected | KEEP |
| speed-ideas-5 | 11-24 | 115/0 | champion | KEEP |
| kvhost-split | 11-21 | 30/0 | protected (s5 ancestor), worktree | KEEP |
| weight-analysis | 11-22 | 1/57 | protected | KEEP |
| kv-hotcold | 11-18 | 4/0 | category A but live worktree wt/kvhot (2 dirty) | KEEP (delete-safe later) |
| b50-cutover | 11-15 | 12/29 | prod_kvflip.py / e4b_prod_compare tools not in s5; worktree autoengine-cutover (47 dirty) | KEEP |
| r4-fadpas | 11-15 | 4/4 | ported (GGML_SYCL_FA_DPAS_F16 in s5) but worktree autoengine-r4-fadpas (3 dirty) | KEEP, delete when worktree retired |
| xtier | 11-19 | 7/7 | measured not adopted (-2..-10 % decode); worktree wt/xtier (12 dirty) | KEEP, delete when worktree retired |
| r2-mtpmerge | 11-14 | 7/7 | 0563 DROPPED for acceptance drop; the FIX commit came after and was never re-measured | KEEP - re-test |
| r2-preload | 11-14 | 21/21 | cold load 27B 15.3->8.55 s, Flash-Next 12.35->3.65 s (0.30x); AE_LOAD_TIMING / preload not in s5 | KEEP - forgotten (load time) |
| cache | 11-13 | 39/39 | GPU tier sizing to 1.5 GiB/card margin +3.8 % (SSD-tier config); rust/expert-cache crate not in s5 | KEEP - re-check if tier config returns |
| dense | 11-13 | 4/4 | GGML_SYCL_COMM_DEVICE_WAIT + trimmed MTP head under tensor split; only in BRANCHES.md | KEEP - unfinished |
| q6k | 11-14 | 2/2 | GGML_SYCL_Q6K_NCOLS not in s5 code; only premise check measured | KEEP - unfinished |
| r3-27bfuse | 11-15 | 5/5 | 27B small-launch fusions (FUSE_GATED_NORM/GDN_GATHER/RESID2) not in s5; paused before GPU pass | KEEP - unfinished |
| r5-rowinv | 11-14 | 2/2 | test-backend-ops rowinv mode, test only | KEEP |
| speed-ideas-4 | 11-20 | 33/1 | 1 commit "Skip output ID input in KV-only MTP catch-up" (23e10c2d) not in s5 | KEEP - check/cherry-pick |
| sensenova-loop | 11-19 | 4/4 | sensenova_loop arch not in s5 engine | KEEP - separate model port |
| r1-coldstart, r3-repack, r3-spill, r4-plancache, r4-startenv, r5-gpulayers | 11-14 | 1-11 | harness/planner knobs (prewarm --max-mbps, AE_LOAD_REGEX_ONCE, spill tier, planner --cache-ram, startup env pack, expert_gpu_layers) none in s5, none measured | KEEP - unfinished harness |

## Ask owner
b50-opus-s0-g0-wip, b50harness, b50live, b50q (11-14 "WIP: pause checkpoint (owner pause order)" state/job snapshots, 1-7 commits each). Old B50 Stage-0 work; safe to tag+delete if not needed.

## MS02 local worktrees (not changed)
| path | branch | dirty files |
|---|---|---|
| ~/noevia-work/autoengine | master 2c097963 | 21 |
| autoengine-cutover | b50-cutover | 47 |
| autoengine-live | detached 51da5805 | 0 |
| autoengine-r4-fadpas | r4-fadpas | 3 |
| wt/kvhost-split | kvhost-split | 1 |
| wt/kvhot | kv-hotcold | 2 |
| wt/speed-ideas-5 | speed-ideas-5 | 6 |
| wt/xtier | xtier | 12 |
All 70 local branch tips matched the remote (no local-only commits).
