# Dead ends ledger (2026-11-24)

Every deleted autoengine branch and every dropped arm, with where it lived and the measured reason.
Restore: full bundle `ms02:/srv/noevia-models/b50-scratch/branch-audit/autoengine-all.bundle` (all 70 branches as of 22:26Z);
category B and pass-2 branches also have tag `archive/<branch>` on GitHub. Worktree leftovers: `<name>.patch` + `<name>.untracked.tgz` in the same folder.
Sources: BRANCH-AUDIT.md, IDEAS-MATRIX.md, RESULT-neon.md, RESULT.md, autoengine ITERATIONS.md (in speed-ideas-5).
Note: the 55-min b50-backup.sh loop does `git push --all` from ~/noevia-work/autoengine, so deleted branches were also deleted locally there (commits stay in tags/bundle).

## A. Branches merged before delete (nothing lost; code lives in master or speed-ideas-5)
| what | path | why gone | retry? |
|---|---|---|---|
| b50-linkstall, b50link-ring, b50live2, xfix (b50-link xchg + ring) | master | merged; b50link in 81 s5 files | n/a |
| dense-v31, expredict, hotx, iq4reorder, mbest, opcheck, plan3, quick, verify, vbatch, ssdport, rsport, trimts | master | merged (iq4reorder +11.3 % 27B @4K, job 0539, GGML_SYCL_IQ4_REORDER live) | n/a |
| r1-flagsweep-27b/fn, r1-prefill-xchg, r2-audits, r2-hygiene, r2-topkmask (0565 -1.8/+2.9 % noise), r5-planctx, r5-timeline | master | merged | n/a |
| r1-sparsefa (GGML_SYCL_SPARSE_FA, MAX_ROWS) | master + s5 fattn-sparse.cpp | merged; +21.3 % @64K mr4 (job 0621) is in the champion | n/a |
| r3-fnlayout (-ts 42,7 + --spec-draft-device SYCL0) | master | superseded by D25: on current champion SYCL0 draft = -9.7 % tg (25j) | no |
| r3-statepath (GGML_SYCL_GET_2D, --ctx-checkpoint-tail) | master only | never measured; not in s5 | only if state-save path becomes a bottleneck |
| speed-ideas, speed-ideas-2, speed-ideas-3 | ancestors of speed-ideas-5 | merged | n/a |
| kv-hotcold (kvhot bench) | ancestor of s5; worktree wt/kvhot -> kvhot.patch (kvhot-bench.sh edit) + out/ | merged; hot/cold KV became Split-KV K4 | n/a |

## B. Branches with unique work, tagged archive/<name> then deleted
| what | path | measured reason | lesson / retry |
|---|---|---|---|
| b50link (feature-gated crate) | archive/b50link | superseded: identical to master rust/b50-link (BRANCHES.md) | none |
| bf16nc / bf16det (GGML_SYCL_BF16_NCOLS, DNN_DETERMINISTIC, [FA-KERNEL]) | archive/bf16nc, archive/bf16det | ported to s5; 0526 ABAB INVALID (cache-unstable) | n/a |
| r5-rowinv-probe | archive/r5-rowinv-probe | throwaway probe merge | none |
| iq4glu (fused gate+up IQ4_XS) | archive/iq4glu | 0551 NEUTRAL +1.9 % @4K; fused glu path already in s5 mmvq | no |
| r1-kv-once (GGML_SYCL_FA_GQA_PAD 1/2) | archive/r1-kv-once | DROPPED 11-14T13:23Z: no gain over tile kernel | DPAS f16 replaced it |
| r2-fnalias (LLAMA_ALIAS_MERGE) | archive/r2-fnalias | 0564: @4K +7.6/-3.9 %, gate fails | no |
| r4-cpumoe (GGML_CPU_MMID_MULTIROW) | archive/r4-cpumoe | ported to s5 | n/a |
| r3-mmidq2 (GGML_SYCL_MMID_Q2_0) | archive/r3-mmidq2 | ported to s5 (job 0721 never run) | only with a Q2_0 model |
| b50-prefetch (pf1r hint, dn1 DNN=0) | archive/b50-prefetch | dn1 -15 % short decode (0566); pf1r neutral, config cache-unstable (0562) | no |
| b50-ssd (AE_SSD_STRIPE two-disk stripe) | archive/b50-ssd | 5.49 < 6 GB/s gate, cold replay -14 % (QLC root disk) | only with 2nd fast NVMe |
| b50-opus-s0 (Stage 0 G0) | archive/b50-opus-s0 (research/S0-G0.md) | G0 FAIL: faults over budget | superseded by f16 on-GPU path |
| b50-opus-s0-g0-wip, b50harness, b50live, b50q | archive/<name> | 11-14 pause-checkpoint state snapshots, unused since | none |
| xtier (AE_EXPERT_LAYOUT, expert tiers) | archive/xtier; wt/xtier -> xtier.patch (SUMMARY.md) + untracked.tgz (a-2,c-2,f-1,f-2 results) | tiers -2..-10 % decode, -50 % prefill vs plain fit | no; MoE cache U-curve (25t) is the better lever |
| r4-fadpas (GGML_SYCL_FA_DPAS_F16) | archive/r4-fadpas; autoengine-r4-fadpas -> .patch (rules.json) + state r4fadpas-27b-off/on | ported: K3 DPAS f16 (+10.6 %, 24a) is in champion | n/a |
| b50-cutover (prod_kvflip.py, e4b_prod_compare) | archive/b50-cutover; autoengine-cutover -> untracked.tgz (state/e4bprod*, server logs) | one-off production KV flip 11-15, done | reuse tool from tag if prod flips again. GitHub branch NOT deleted: it is the repo default branch |
| cache (rust/expert-cache, 0309 tier margin) | archive/cache | +3.8 % only on old SSD-tier config; nextmix prefetch +56 % hits, decode ~0 (0304) | only if SSD tier returns |
| r5-rowinv (test-backend-ops rowinv) | archive/r5-rowinv | test-only, unused | if multi-row parity bugs reappear |
| speed-ideas-4 tip 23e10c2d "Skip output ID input in KV-only MTP catch-up" | archive/speed-ideas-4 | not in s5, never measured alone | cheap cherry-pick + 1 check |
| r1-coldstart (cachectl prewarm --max-mbps) | archive/r1-coldstart | never measured; not used by champion | with r2-preload if load time matters |
| r3-repack (AE_LOAD_REGEX_ONCE, -fit off) | archive/r3-repack | never measured | low value |
| r3-spill (disk spill tier, cache-check p4) | archive/r3-spill | never measured; superseded by Split-KV K4 | no |
| r4-plancache (planner --cache-ram/--ctx-checkpoints) | archive/r4-plancache | fnckpt job never run | if multi-turn reuse matters |
| r4-startenv (start-up env pack) | archive/r4-startenv | gate (b) never evaluated | no |
| r5-gpulayers (expert_gpu_layers) | archive/r5-gpulayers | never measured; MoE cache sizing covers it | no |
| autoengine-live worktree (detached 51da5805) | commit in archive tags; no changes | unused since 11-14 | n/a |

## C. Dropped arms (IDEAS-MATRIX / RESULT-neon), all on speed-ideas-5 images
| what | path | measured reason | retry? |
|---|---|---|---|
| Shared KV reads SHARED_KV=1/3/4 (speed-r5-a) | job 01, RESULT-neon | 27B 49K 23.39/22.38/21.46 vs 23.46; =4 drifts tok 15 | 214K retest of =2 (16a) only |
| DFlash2 Q8_0 draft (speed-r5-c) | job 03 | 15.64/13.79 tg vs MTP 23.46; acc 28-43 %, pp -13..-19 % | no |
| oneDNN INT8 prefill GEMM (GGML_SYCL_INT8_PREFILL, speed-r5-d) | job 04b | 383/377/357 pp vs F16 414 (-7..-14 %), token DIFF | no |
| UR/Graph (IMMEDIATE, BATCH16, UR v1, GGML_SYCL_ENABLE_GRAPH) | 08b/08b2 | flat (-0.2..-0.4 %), UR v1 deadlocks with b50link | no |
| Q8_1_CACHE (speed-r5-f) | 09b | 31.14 vs 31.14, -1.4 % pp | no |
| MOE_IQ_REORDER=1 on Flash-Next | 10b | 17.66 vs 18.38 (-3.9 %), DIFF tok 28 | no |
| MMID_GLU_FUSED + MMID_GROUPED (speed-r5-k) | 15a/15b | 15.56/15.62 vs 17.10 tg; Xe2 GRF spill | no |
| CPU GGML_CPU_MMID_GLU_FUSED=1 (D13, D27) | 24b2, 25l | 21.39 vs 22.71; 21.60 vs 25.28 tg | no |
| MTP draft vocab 40960 (D14) | 24b2 | acc 83.0 -> 72.4 %, 20.61 vs 22.93 tg | 98K kept (champion) |
| --spec-draft-n-max 3 / 5 / 6 (D15, D17, nmax6-q8c) | 24b2, 25d3, RESULT-neon l.818 | 21.87 / 19.37 / 19.89 tg vs n_max 4 | no |
| Draft head on GPU0 (D25) | 25j | -9.7 % tg, +6.81 ms/pass | no |
| Bigger MoE cache 7900,5100 (D18/D19) | 25f | 20.50/21.52 vs 21.81 tg | no |
| kv_stream: free KV for MoE cache 15.6 GiB | 25t | hit 63.6 -> 78.8 % but 25.28 -> 22.29 tg; U-curve best at 2.8 GiB | follow U-curve, not bigger cache |
| DECODE_FRAC=0.25 heap / pinned USM | 26a, 26d | 9.35 / 7.56 tg (vs 25.28) | no |
| KV host layers h=5 (D16) | 25a | GPU0 15,562 > 15,500 cap | Split-KV replaced it |
| IQ_SLM_Y=8, MMV_Y=16/8 + SLM_Y=16, MMID_GROUPED (D20-D23) | 25g, 25i | flat or -1..-3.7 tg; SLM IQ kernels GRF-bound past 4 warps | no |
| -t 24 / -t 12,16 / -t 16 P+E (D1, D10, D26) | 21c, 21g, 25k | 15.54 vs 17.29; 23.67 vs 25.28 tg | keep -t 8 |
| Prompt-routed cache warm, faster adapt, on-device residency, cpu-share 0.5 (D2-D4, D12) | 21c-21i | slower or neutral (ms/pass +7..+13) | no |
| Container memory cap 54g (D11) | 21h | 155.9 = 157.9 ms/pass | no |
| Pin hot experts as main mechanism (W1), seed-pin50/cpu25..90 | sim + RESULT-neon | 57 % vs LRU 94 %; seed arms slower | PIN_FRAC 0-0.25 only |
| Prune cold experts (W4), merge experts (W5), mixed-bit realloc (W7), outlier channels (W8) | IDEAS-MATRIX W rows | 6.3 % never routed; cosine 0.016-0.037; needs imatrix+KL; top 1 % = 1-2 % energy | W4 with 48K trace; W7 with imatrix |
| --no-kv-offload owner-kvram-cpu100 | 06c | prefill -33 %, llama-moe-cache.cpp:938 abort | no |
| Head-first output order | RESULT.md | -7 % @4K / +7 % @14K, 2/6 exact | no |
| Multi-slot decode --slots 2/4 | round 2 | token drift, little gain | no |
| Activation sparsity (TEAL/CATS), Oceanus KV stream (D5), disjoint slots (D8/D9) | IDEAS-MATRIX | SwiGLU no zeros; CUDA-only; N/A in code | no |
| Lossy shortcuts: stand-in experts, probabilistic accept (D6/D7), Maya MISS_SKIP etc. | IDEAS-MATRIX, RESULT-neon | change answers (greedy parity rule) | never |
| SSD n-gram table (D24), --spec-draft-p-min 0.4 (D28) | IDEAS-MATRIX | in-RAM ngram better; 22.74 vs 25.28 tg | no |
| EP (expert-parallel) across GPUs | not found in IDEAS-MATRIX/RESULT-neon | no measured record; -sm layer already one card per layer (D8) | open, unmeasured |
| Flash-Next in-graph SYCL doorbell + fused CPU-miss (`GGML_SYCL_MOE_DOORBELL=1`, `speed-r5-ak`) | `28c`, `28c2`, `RESULT-neon.md` (reverted `moe-doorbell.hpp`) | Standalone probe (`27c2` 1.49/8.66 us) & 1-layer (`27c4` 0.328/0.580 ms) passed, but full-model `ggml-sycl` decode hung at 49,148->49,152 (`rc=2`, 0 host wakeups) because non-immediate Level Zero command lists buffer `publish`+`wait` without flushing | Retry only with explicit L0 command-list flush or immediate-cmdlist queue dedicated to doorbell without regressing graph launch |
| Fuse `SCALE+UNARY`, `UNARY+SCALE`, `SCALE+CLAMP` (`GGML_SYCL_FUSE_EW_SCALE=1`, `speed-r5-am`) | `29a2` (`RESULT-neon.md`, reverted from `fusion.cpp`/`element_wise.cpp`) | Early-aborted flat at 49K Flash-Next: first-3 decode verify `117.1 vs 117.0 ms/pass` (+0.1 ms, <2% threshold); eliminating ~192 small F32 scale/unary launches is hidden behind the 49 CPU splits and larger matmuls | Retry only after CPU splits are removed (SYCL graph capture) so host launch overhead is exposed |
| Standalone `GGML_SYCL_QUANT_REUSE=3` without `IQ4_REORDER=1` (`Q6_K` shared+2row + `IQ3_S` shared, `speed-r5-an`) | `29c` (`RESULT-neon.md`, `vecdotq.hpp`/`mmvq.cpp` kept for `all-reuse`) | Early-aborted at 49K Flash-Next: first-3 decode verify `115.6 vs 117.3 ms/pass` (`-1.7 ms/pass`, `-1.45%`, below 2% standalone early-abort and 3 ms/pass gate); only reaches >=3 ms/pass when combined with `GGML_SYCL_IQ4_REORDER=1` + `QUANT_REUSE=7` (`-3.30 ms/pass` mean, `-3.60 ms` med `gpu_wait`) | Use combined `GGML_SYCL_IQ4_REORDER=1` + `GGML_SYCL_QUANT_REUSE=7`; revisit standalone only on models with heavier `Q6_K`/`IQ3_S` share (>15 ms/pass) |
| `GGML_SYCL_BF16_NCOLS=4` (2-row vec4 for `10240x320` + 4-row `k8` `mmv_y=8` for `320x10240`, `speed-r5-ao`) | `30c` (`RESULT-neon.md`, reverted `dmmv.cpp`) | Early-aborted at 49K Flash-Next: `114.8 vs 106.7 ms/pass` (`+8.1 ms` regression; `both` `112.2 vs 106.7`); 4-row `k8_4r` register pressure / reduced occupancy hurt `320x10240` | Keep `GGML_SYCL_BF16_NCOLS=3`; if revisiting `10240x320`/`320x10240`, test 2-row alone without 4-row `k8` |
| `GGML_SYCL_FAST_MEMOPS=7` (vec4 `SET_ROWS` + vec4 F32 `ADD`/`ADD+ADD`/`MUL` + vec4/8 `FILL` + skip redundant `fp16` cap checks, `speed-r5-ap`) | `31c` (`RESULT-neon.md`, reverted `set_rows.cpp`/`binbcast.cpp`/`fill.cpp`) | Early-aborted at 49K Flash-Next: first-3 decode verify `103.3 vs 101.3 ms/pass` (`+2.0 ms`, `49152-1` `28.07 vs 28.00 tg`); small mem/elementwise kernels are overlap-hidden behind the 49 CPU splits (`27.2 ms`) and host `launch` (`20.1 ms`), while `OP_PROFILE=1` `q->wait()` inflated `SET_ROWS` to `5.98 ms` | Focus on real critical-path compute/BW walls (`MUL_MAT_ID` `31.5 ms`, `MUL_MAT` `22.8 ms`, `cpu` `27.2 ms`, `launch` `20.1 ms`) |
| `GGML_SYCL_BF16_NCOLS=5` (SIMD16 2-row `k8`/`k4` BF16 GEMV for `10240x320`, `320x10240`, `2560x512`, `speed-r5-ap2`) | `32a` (`RESULT-neon.md`, reverted `dmmv.cpp`) | Early-aborted at 49K Flash-Next: first-3 decode verify `118.6 vs 103.4 ms/pass` (`+15.2 ms` regression; `both` `112.8 vs 103.4`); 2-row `NC=5` (`acc0[5]+acc1[5]` + `w0[8]+w1[8]`) exceeded Xe2 SIMD16 GRF budget and lowered occupancy | Keep `GGML_SYCL_BF16_NCOLS=3` |
| `GGML_SYCL_QUANT_REUSE_V2=3` (`IQ4_XS`/`IQ4_NL` SIMD16 register-LUT 2-row + `Q4_K` 2-row for `ncols 5..8`, `speed-r5-aq`) | `33a` (`RESULT-neon.md`, reverted from `mmvq.cpp` in `b4a64edf`) | Early-aborted at 49K Flash-Next: first-3 decode verify `112.6 vs 104.2 ms/pass` (`+8.4 ms` regression; also dragged `all` `QUANT_REUSE_V2=7` to `102.7 vs 104.2`); `IQ4_XS`/`IQ4_NL` SIMD16 2-row register pressure + `Q4_K` `rows_per_sg=2` at `ncols=5` regressed occupancy | Keep `GGML_SYCL_QUANT_REUSE=7` + `GGML_SYCL_QUANT_REUSE_V2=4` (`qwg4`, `-2.05 ms` `gpu_wait`) |
| `GGML_SYCL_BF16_NCOLS=6` (SIMD16 split-K `NSG=4` for `10240x320`/`2560x512` + SIMD16 `k4` 1-row for `320x10240`, `speed-r5-aq`) | `33a`/`33b` (`RESULT-neon.md`, reverted from `dmmv.cpp`) | Alone in `33a` gave `-0.88 ms` wall (`100.29 vs 101.17`), but in `33b` combo (`aq-win` vs `aq-no-bf16`) regressed `gpu_wait` (`45.98/med 46.09` vs `45.05/med 42.66`) and `tg mean` (`29.35 vs 30.18`) | Keep `GGML_SYCL_BF16_NCOLS=3` |
| `GGML_SYCL_ENABLE_GRAPH=2` (per-device SYCL command graphs on 2x B50, `speed-r5-ar`) | `33b` (`RESULT-neon.md`, reverted from `ggml-sycl.cpp`) | Cleanly recorded `1,641` and replayed `12,000+` graphs with `0` fallbacks, cutting `launch 20.98 -> 15.11 ms (-5.87 ms/pass)`, but per-split Level Zero command-list dispatch/re-recording added `+13.51 ms` to `gpu_wait` (`45.05 -> 58.56 ms`, med `42.66 -> 58.38 ms`) -> net `+7.43 ms/pass` (`wall 98.56 -> 105.99 ms`, `tg med 29.69 -> 26.34`) | Do not use SYCL graphs with 98 CPU/GPU splits; only viable if CPU splits are eliminated so whole-layer/whole-pass graphs capture |
