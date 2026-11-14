# Engine backlog: stale-branch and TODO scan (b50-haiku-todo, 2026-11-13 ~20:40Z)

Read-only scan. Master 93633a6 plus branches b50link, cache, dense (read with git grep/show, no checkout).
Phase 1 models: **FN** = Qwen3.8-Flash-Next IQ3_XXS, **27B** = Qwen3.8-27B. "Plan" = research/INTEGRATION-PLAN.md stage/section.

## Code markers (rust/, ae/, tools/, engine/*.sh, engine/launch, engine/images, bin/)

Zero TODO/FIXME/XXX/HACK markers in our code on master, b50link, cache or dense. The only "later"/"parked" hits in code are
false positives (`ae/rules.py:11`, `rust/ae-quick/src/store.rs:108` string literal, `rust/b50-link/src/ring.rs:215`,
`rust/b50-link/src/link.rs:41,249` SAFETY comments, `verify_batch.h:78`). Vendored engine/inferssd, engine/strata, engine/llama*
are skipped. The two real code notes are the b50-link "parked"/"known bug" markers below (rows U2, P1).

## A. Unplanned, not stale (first)

| # | Item | Source | Model | Plan | Stale? |
|---|------|--------|-------|------|--------|
| U1 | IQ4_XS and IQ4_NL are not on the reorder MMVQ path (`ggml_sycl_supports_reorder_mmvq`), about 19 % of bytes per pass run generic AoS. Upstream IQ4 reorder is open #31998. Plan §10 covers IQ3 only. | agents/b50-dense.STATE.md (lever 3 note, ~08:20Z) | 27B (per note) | not in plan (§10 intel 4 is IQ3 only) | no |
| U2 | b50-link `trace` feature breaks oneMKL GEMM JIT under LD_PRELOAD. Fix or keep the shim off oneMKL paths. Flash-Next's oneMKL GEMM is the affected path. | rust/b50-link/README.md:23-24, src/lib.rs:7-8, agents/b50-link.STATE.md:194 | FN | not in plan | no (STATE:220 says the ring was measured shim-free, so priority is low) |
| U3 | llama.cpp follow-ups #27861 (GPU-resident LRU), #30594 (profile prefill, zero-upload), #31095 (split at backend). Only #32076 is in plan §10. | PORT-CANDIDATES.md:549 | FN | not in plan | no (open upstream) |
| U4 | li52 priority (2): make the draft head add real speed on FN. Head-on gave +4.4 % (025d), +3.7 % later; no stage targets head speed itself. S1.5 and S2.4 cover draft length only. | ITERATIONS.md:192 | FN | partly (S1.5, S2.4) | no |
| U5 | Python loop.py, iterate.learn and runner still call the Python planner (placement/predict/ceiling). The rsport branch was DONE but says this is not covered. | agents/b50-rsport.STATE.md:9 | FN, 27B | not in plan (S5.2 is rules.json terms, not the port) | no |
| U6 | DeepSeek op-check 0158 parked; DeepSeek is Phase 2 (owner li52). Not a Phase 1 item, so no plan row. | ITERATIONS.md:59, :159 | none (Phase 2) | not in plan (Phase 2, G5 needs owner go) | no |
| U7 | Unverified parked jobs 0063/0064/0065/0080/0093/0094 (lead "Parked" note). No ITERATIONS row found, so status is unknown. Lead to confirm or drop. | agents/b50-lead.STATE.md:66 | ? | not in plan | unknown |

## B. In INTEGRATION-PLAN (stage cited)

| # | Item | Source | Model | Plan | Stale? |
|---|------|--------|-------|------|--------|
| P1 | b50-link step-2a relay (`--features relay`) parked: ring-reuse/timeline race needs a device-timeline-reset fix. | rust/b50-link/README.md:25-26, src/lib.rs:8-9 | 27B | S2.1 (non-draining exchange; relay shape) | no |
| P2 | Confidence-scheduled draft length and n/p_min re-sweep (046a/046b). | ITERATIONS.md:290, :310; agents/b50-dense.STATE.md "Next" | 27B, FN | S1.5, S2.4 | no |
| P3 | n-gram + MTP drafter (`draft-mtp,ngram-mod`, d04a) to measure. | agents/b50-dense.STATE.md "Next" | 27B | S3.1, S3.2 | no |
| P4 | Lever 2: L0/UR runtime env (v2 adapter, immediate cmdlists, event scope) on allreduce host waits; split ratio. | agents/b50-dense.STATE.md "Next" | 27B | partly S2.1 (env tuning not named) | no |
| P5 | Learn() confirmation: measured_best needs 2 runs before it replaces a default. | ITERATIONS.md:309 | FN, 27B | S0.2 (two-run confirmation) | no |
| P6 | TEAL probe (dump matmul input magnitudes; go only if union sparsity >= 35 %). | ITERATIONS.md:280 | 27B | S5.5 | no |
| P7 | Async host scheduling / zero-overhead scheduling, waits for b50-link 2a. | ITERATIONS.md:290; PORT-CANDIDATES.md:483, :504 | FN, 27B | S5.4 | no |
| P8 | Expert page-cache fix: no MAP_POPULATE on expert maps, drop dormant pages, RAM expert cache. Page-cache state swings decode up to 35 %. | ITERATIONS.md:303; PORT-CANDIDATES.md:584 | FN | S0.3 ("do first"), S0.4, S5.1 | no |
| P9 | IQ3 reorder for GPU-resident experts ("check first"); GGML_SYCL_MOE_IQ_REORDER built, unmeasured. | ITERATIONS.md:49; PORT-CANDIDATES.md:586 | FN | §10 intel 4, S1.1 | no |
| P10 | Hot-expert pin verdict under C1 (045f-i), then on top of S1.1 layout. | ITERATIONS.md:286-288; plan §1 | FN | S1.2 | no |
| P11 | Device-side MoE scheduler + grouped GEMM (#29245, #30156); SLM-free grouped GEMM #31428 follow-up. | PORT-CANDIDATES.md:592 | FN (prefill) | S1.7, S4.6 | no |
| P12 | Windowed expert re-rank (online hot set). | ITERATIONS.md:258; PORT-CANDIDATES.md:502 | FN | S1.8 | no |
| P13 | Flash-Next KV in RAM with a sparse QSA gather. | ITERATIONS.md:224 | FN | S4.4 | no |
| P14 | Fused cross-layer launches (#31753, #31750), FA tile re-sweep (#31968). | plan §10 intel 1, 3 | 27B | S2.5 | no |
| P15 | Wide mat-vec for verify windows (#31528 successor). | PORT-CANDIDATES (intel row) | 27B | S2.3 | no |
| P16 | Sequoia tree planner, Quest, ShadowKV, MagicPIG and similar. | PORT-CANDIDATES.md:621-627 | - | rejected (§10, §11) | n/a |
| P17 | Pinned-staging expert reads (Level Zero copy queue). | PORT-CANDIDATES.md:584 | FN | S5.1, §10 intel 2 | no |

## C. Stale (superseded; cite the later entry)

| # | Item | Source | Model | Plan | Superseded by |
|---|------|--------|-------|------|---------------|
| S1 | "Next: finish ssdport, then send MTP verify batches through the sink." | ITERATIONS.md:90 | FN | - | ssdport + verify batches measured 018b-025g; 025d head on |
| S2 | "Next: 043a = default build with n-cpu-moe layout + MTP." | ITERATIONS.md:243 | FN | - | 043a done; measured_best merged 325646c (ITERATIONS:251) |
| S3 | "IQ3_XXS 020b/020c cancelled; UD files deleted after IQ3 passes." | ITERATIONS.md:131-132 | FN | - | IQ3 passed (ITERATIONS:160); UD q4 111G deleted (lead STATE:103) |
| S4 | "027B gap: 032a runs old image in my harness." | ITERATIONS.md:192, :201-202 | 27B | - | 032a done: 21.33 short, same as 030b (ITERATIONS:202) |
| S5 | DESIGN.md:141 "InferSSD SSD streaming unproven on SYCL; jobs 0100/0101 pending; read results, port to Strata's tier." | DESIGN.md:141 | FN | §11 (no Strata path) | 015r, 018a, 020a, 025 measured on our combo build; Strata path dropped |
| S6 | DESIGN.md:207-208 R3 "Ornith on the Strata path" and R1/R2/R4 Strata Phase B. | DESIGN.md:203-210 | Ornith (not Phase 1) | §11 "no second runtime" | owner li31 scope: Flash-Next + 27B only |
| S7 | DESIGN.md:13 "DeepSeek-V4-Flash next"; DESIGN.md:126 "One binary is a later step" (Strata family). | DESIGN.md:13, :126 | - | - | li31 scope; §11 |
| S8 | SYCL graph replay step 021 "held for my next GPU slot". | ITERATIONS.md:111 | 27B | rejected (§1) | closed by measurement |
| S9 | nextmix prefetch hint (ionice build, 0303 queued). | agents/b50-cache.STATE.md:25-30; ITERATIONS.md:122 | FN | §1 "unfused nextmix" closed | withdrawn at 10:28Z |
| S10 | b50-cache: "nothing pending except autoengine's merge of cache@2bbc72c". | agents/b50-cache.STATE.md:55 | FN | - | applied as config only (ITERATIONS:133) |
| S11 | b50-link: "PENDING autoengine merge + 026e/026f + ring default, THEN DONE." | agents/b50-link.STATE.md:219 | FN | S2.1 | 026e done (ITERATIONS:206); DONE.1-ring-flashnext present |
| S12 | b50-link: "DECISION PENDING: step-2a relay needs owner C++ exception." | agents/b50-link.STATE.md:62-64 | 27B | S2.1 | later STATE guidance and li52 priorities (STATE:209-210) |
| S13 | b50-link: "measure job 0042-0411-link-s1-trace; step 2a design pending 0411 numbers." | agents/b50-link.STATE.md:23, :29 | 27B, FN | S2.1 | 026a-e ring A/B and 0411 results superseded |
| S14 | b50-dense DFlash2 "PARKED": Rust safetensors-to-GGUF converter if needed. | agents/b50-dense.STATE.md:44-46 | 27B | §1 "DFlash2 -19 %", §11 "no new drafter weights" | DFlash2 failed here (measured); converter not needed |
| S15 | "Relay: Phase 1 goal 1 counts only with head on; 015r is the reference row." | ITERATIONS.md:90 | FN | - | goal 1 MET 15:40Z (ITERATIONS:160); 025d |
| S16 | b50-lead "Next after 09:40Z" and "Next for me: watch goal 3". | agents/b50-lead.STATE.md:5, :103 | - | - | goal 3 MET 030b (ITERATIONS:182) |

## Counts

- Code markers in our paths: 0 real TODO/FIXME/XXX/HACK. 4 false-positive "later/parked" hits.
- Doc items scanned: ITERATIONS.md 310 lines, DESIGN.md 213, PORT-CANDIDATES.md 648, research/INTEGRATION-PLAN.md 248, plus 6 b50-*.STATE.md files.
- Rows: 7 unplanned (U1-U7), 17 planned (P1-P17), 16 stale (S1-S16).

## Notes

- Not reconciled row by row: PORT-CANDIDATES ranked rows (rank tables, not explicit backlog markers). Their adopted or rejected verdicts are in plan §9-§11.
- The file is untracked in master's working tree. Not committed (read-only scan). Master owner (agent-autoengine) can commit it.
