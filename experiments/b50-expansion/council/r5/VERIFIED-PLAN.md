# Council r5: verified plan (verifier: Fable, 2026-11-14 ~20:42Z)

Inputs: council/r5/{opus-1..4,research-1..2}.md (all six DONE by 20:37Z).

What I checked myself, on autoengine master c6975cae (`engine/llama`, `rust/`, `ae/`, `tools/`):
- the cited code for every accepted item and for every rejection that rests on code;
- the 27B GGUF header (ssm_alpha / ssm_beta types), `state/ssd/.../experts.tsv` (opus-3's layer set, recomputed),
  `state/topkmask/ab/fit-off.r1/server.log` (draft buffer sizes), `state/hygiene/ab/*/server.log` (first-request times);
- host facts by read-only commands: cgroup mount options, evalq's cgroup, CPU flags, local image list, `evalq status`.

I ran nothing on the GPUs, started no containers and queued no jobs. I did not re-fetch the researchers' web sources. I did
not re-run opus-1's CPU top-k benchmark, opus-4's `ae-plan` runs (E3, E4) or its 27B load-time and slot-wait numbers (E2, E7).

**Queue reality.** One job is running and 11 are queued (0610 running; 0600, 0611, 0612, 0613, 0620, 0710, 0720, 0721, 0750,
0904, 0906). So this round is code-only first. Items 1 and 2 need no GPU at all. Most other items ride on jobs that are
already queued.

**Rules for every brief** (unchanged from r4)
- GPU work only through `~/noevia-work/evals/bin/evalq` (B50 lock, one model on the GPUs at a time, no 09:00-09:30Z jobs, one
  queued job per worker, <= 60 min per job). Speed runs are void if marked NOISY. Flash-Next speed A/Bs use C1 (drop + prewarm
  per run, interleaved ABAB, both pairs must agree).
- Image builds use master's build script (build.lock, E-cores, own container name). Remove own build leftovers at DONE.
- Never stop or restart `noevia-*` containers. No host or kernel changes. Nothing in Nextcloud-synced folders. Do not edit
  `state/live/frozen.json`.
- New logic in Rust. C++ only for ports and for wiring into existing code, every C++ change behind a switch that defaults to
  off. Items marked **C++ scope** add logic to existing C++ and need the lead's OK on that point first.
- Quality: Flash-Next inside its A/A floor (top-1 0.989, KL 0.0008), smoke >= 8. 27B: greedy 3 x 512 byte-identical where the
  brief says so, else G2 pass (top-1 >= 0.99, KL <= 0.005) and smoke >= 9.
- Worker setup: worktree `~/noevia-work/autoengine-r5-<name>`, branch `r5-<name>` off current master unless stated, builds
  through `~/bin/devrun`, local commits, reports to `agents/b50-lead.INBOX.md`.
- Gains are single-item estimates. They do not add up, and none may be quoted before its own measurement.

## What the checks found

| Claim | Verdict |
|---|---|
| opus-4 E3: the planner drops measured_best for any context above the measured one | **Correct in code.** `measured_best_variant` returns `None` when `c < ctx` (planner.rs:951-966). Both `measured_best` rows in rules.json have ctx 32768. I did not re-run the planner to see which variant then wins. |
| opus-4 E5: health polls every 3 s and 5 s | Correct (`ae/bench.py:81-95` sleeps 3 s; `tools/live_run.py:773-790` sleeps 5 s). |
| opus-4 E1: with hygiene on, Flash-Next request 1 is ~2.7-3.1 s, not 8-12 s | Confirmed on one pair: hyg1.r1 2,718 ms (58 tokens) then 1,335 / 1,491 ms; hyg0.r1 8,111 ms then 1,729 / 1,709 ms. So r4 item 1(b)'s ship rule (<= 0.4x) cannot pass as written. |
| opus-4 #2: hygiene drops file pages with `posix_fadvise(DONTNEED)` after each GPU upload | Correct (llama-mmap.cpp:819-850, llama-model-loader.cpp:1863). That every 27B restart is now a cold load follows from the code; no run has measured it. |
| opus-1: backend sampling is refused under tensor split, so the 021b `-bs` row measured nothing | Correct (llama-context.cpp:2209-2212, the warning text matches). |
| opus-1 #2: every mat-vec quantises its own activation; nothing shares it | Correct (`quantize_row_q8_1_sycl` per call, ggml-sycl.cpp:3854-3861; no share or cache symbol in ggml-sycl). The DeltaNet layers feed one input to `wqkv`, `wqkv_gate`, `ssm_beta`, `ssm_alpha` (qwen35.cpp:242-246, :357-363). |
| opus-1 #2: `ssm_alpha` and `ssm_beta` are 5120x48 q8_0 on the 27B | Correct: 48 + 48 tensors, all Q8_0, (5120, 48), from the GGUF header. |
| opus-1 #2(b): the merged alpha + beta is bit-identical | **Not shown.** r2-fnalias measured its alpha + beta merge at ~1e-6 difference above one row (ITERATIONS 17:45Z; that was BF16, a different kernel). Identity must be tested, not assumed. Also not in the paper: the tree already names a merged tensor (`blk.%d.ssm_ba`, llama-arch.cpp:633) and the tensor-split config already handles it (llama-model.cpp:454, :628-630). The worker should start from that path. |
| opus-1 #1: `tools/moe-profile.sh` ran VTune xpu-offload; the old image has VTune | Correct (moe-profile.sh:19-21). `llama-sycl:459ab1cd-combo-b50` is still present locally (16.5 GB). No current build script installs VTune, so the item needs a derived image. |
| opus-2 #2: `--spec-draft-n-ubatch` exists and no launch path sets it; the draft context reserves 1,340.73 MiB on SYCL1 against 940.31 MiB for the main one | Correct (arg.cpp:4225; speculative.cpp:2795-2797; no hit in rust/, ae/, tools/, rules.json, frozen.json; fit-off.r1 server.log sched_reserve lines). The saving per ubatch value is the paper's estimate. |
| opus-2 #1: CPU-expert MUL_MAT_ID is offloaded per ubatch and every expert is uploaded again | Code as cited (ggml-backend.cpp:1414-1417, `sched_copy_experts` llama-context.cpp:3812). The 69-73 % upload share is a fit to two measurements (hot pin +17 %, ncm34 +15 %), not a measurement. |
| opus-2 #3: the "kq mask time" timer is commented out | Correct (llama-kv-cache.cpp:1967, :1991). The 1-3 % gain is an estimate. Overlap the paper does not weigh: the held r2 item (implicit causal mask in the oneDNN prefill attention) would remove the 27B mask altogether. |
| opus-2 #4: fit128k's filler is random words | Correct (`synth_text`, ae/bench.py:33-42; fit128k.py:84). **But** "no Flash-Next profile beyond 4K" is already being fixed: job 0611 (r1-flagsweep-27b, Flash-Next per-op profile at 4K / 64K) is queued. |
| opus-3 #2: 13 smallest layers of 0-25 = 8.39 GiB, 24.6 % of CPU-expert bytes, all with Q2_0 downs | **Exact.** Recomputed from experts.tsv: same 13 layers, 8.386 GiB, 24.61 %; every one has the 460,800-byte down; 30 of 48 layers do. Layers 34-41 are 7.446 GiB, 21.85 %. |
| opus-3 #2: at 3 rows a GPU expert layer of an unsupported type copies ids to the host and waits | Correct (ggml-sycl.cpp:5944-5998). |
| opus-3 #1, #5: scheduler functions and the blocking copy | Correct (`ggml_backend_sched_copy_input` :2131, `_prefetch_inputs` :2186 with `tensor_get_async` :2228, `_compute_splits` :2239). Plan row S1.3 exists (INTEGRATION-PLAN.md:116) and has no ITERATIONS row. |
| opus-3 #3: cgroup v2 with `memory_recursiveprot`; evalq runs in `app.slice/evalq.service` | Correct. It follows that C1-prewarmed expert pages are already charged outside the Flash-Next container. That weakens r4 item 4's "checkpoint growth evicts expert pages inside the 50g cgroup": it holds only for pages the container faulted itself. |
| `classify` uses `layer < n_cpu_moe` | Correct (rust/cachectl/src/lib.rs:55-58). |
| research-1 #5 (AMX) | The CPU is a Core Ultra 9 285HX; `/proc/cpuinfo` has no amx flag. |
| research-2 #1 (large GRF) | Already on: R2-AUDITS found 867 kernels at 256 GRF from the auto large-GRF option, and no spills in the hot decode kernels. |
| research-2 #4 (`GGML_SYCL_USM_SYSTEM`) | The switch is already in the fork (ggml-sycl.cpp:517, default 0). |

## Accepted items, ranked by gain per effort and per GPU minute

### Wave 1: start now (code first; most GPU checks ride on queued jobs)

**1. Planner keeps the measured config at longer contexts** - source: opus-4 #1
- Goal: above 32,768 tokens the planner silently drops both measured configs and falls back to a physics pick. Any launch
  that goes through the plan at the real contexts (65,536 and 135,168) then runs an older, slower setup. Estimate for those
  launches: 27B about +16-20 % decode, Flash-Next about +35-40 %. The live window uses frozen.json and is not affected.
  This also blocks r2 item 13 (router launch parity).
- Worker: Opus medium. Worktree `autoengine-r5-planctx`. **Rust and Python only.** r4-plancache edits `base_config` in the
  same file: agree a merge order with that worker, or give this to it as its next part.
- Files: `rust/ae-plan/src/planner.rs` (`measured_best_variant` :951: when `c < ctx`, copy the measured config with the
  requested ctx, run `placement()`, keep it if the fit passes or a `measured_fit` row shows the same config loaded at
  >= ctx; label `<image>/measured-best@<c>`; `plan`: mark unmeasured variants `ranked_below` when their physics tg is above
  1.5x the model's measured tg), `rust/ae-plan/src/rules.rs` (`measured_fit`), `ae/planner.py` (:635-680, parity),
  `rules.json` (`measured_fit` rows from job 0513 with their image), `tests/test_rust_plan.py`.
- Part (c) of the paper (a measured row may name `ae-llama-master` plus the switches it needs) is a second commit, only for
  a model with an identity record: the 27B has one (0553, 8/8), Flash-Next waits for r4 item 2.
- Tests: golden tests on the real headers (27B at 32,769 / 65,536 / 131,072 gives the measured config with the iq4ro env;
  Flash-Next at 65,536 through the fit, at 135,168 through the `measured_fit` row; a synthetic config that fits at 32K but
  not at 128K with no row still returns none); Flash-Next at 65,536 never names `upstream/tiered` as best; plan argv at the
  live contexts equals frozen.json's flags except image and ctx, gaps printed; Rust / Python parity suite.
- GPU check: none.
- Ship: all tests pass; no plan change at ctx <= 32,768.

**2. Readiness detected in 0.25 s** - source: opus-4 #3
- Goal: the harness notices a ready server up to 3 s late (5 s in live_run). Estimate: -1.5 s per server start in every
  bench and evalq arm, -2.5 s per live start, and `load_s` readable to 0.25 s, which the load-time gates of r2-preload and
  item 13 need. No engine change.
- Worker: **autoengine** (owner of `ae/bench.py`). XS; Sonnet medium would also do.
- Files: `ae/bench.py` `wait_healthy` (0.25 s for the first 120 s, then 2 s; deadline and the 60 s watchdog line stay),
  `tools/live_run.py` `wait_healthy` (HTTP every 0.25 s; `live_state()` and `check_abort()` stay on their 5 s timer), both
  also record `t_ready_log` from the "model loaded" line.
- Tests: fake server healthy at 1.1 s returns in <= 1.35 s; timeout still raises; watchdog line still prints; mocked
  `live_state` is called at most once per 5 s; an abort mid-wait still restores.
- GPU check: none. Ship: tests pass. **Note in ITERATIONS that `load_s` reads ~1.5 s lower from this commit on**, so old
  and new load rows are not compared across it.

**3. Smaller ubatch for the draft context (flags only)** - source: opus-2 #2
- Goal: on Flash-Next at 128K the one-layer draft context reserves more GPU1 memory (1,341 MiB) than the 48-layer main
  context (940 MiB), on the card with 1.0 GiB to spare. Estimate: 0.35-0.8 GiB less on GPU1; speed unchanged. Lossless (the
  target verifies every token). It is the room the 128K live window, item 12 and the layout cells need.
- Worker: Opus medium, or **r1-flagsweep-fn** (it owns the fit128k job). Worktree `autoengine-r5-draftub`. No engine change.
- Files: `rust/ae-plan/src/planner.rs` (`base_config`: `--spec-draft-n-ubatch` per model, smaller draft buffer in the VRAM
  fit), `ae/planner.py`, `rules.json` (`draft_ubatch`), `tools/live_run.py` `build_run_argv`, `rust/ae-launch`.
- Tests: golden plan test, parity suite, `live_run` argv test.
- GPU check: rides on a queued Flash-Next job. Two load-only launches (512, 256) to read the sched_reserve lines; at the
  best value one C1 pair (prefill 3.6K and 63K, decode @4K, acceptance, G2), one fit128k for the GPU1 peak, and a 3-turn chat
  at `-lv 4` with no "extracting the h_nextn rows to host memory" warning. Record the 27B's draft buffer from its load line.
- Ship: GPU1 peak at 128K lower by >= 0.4 GiB; prefill within -1 %; decode within +-1 %; acceptance within +-0.02; G2 pass,
  smoke >= 8.

**4. Scheduler split timeline for Flash-Next (plan row S1.3, never staffed)** - source: opus-3 #1
- Goal: no speed gain. One log line splits a Flash-Next pass into GPU wait, copy to host, CPU expert time, copy back and
  launch time, at 1 and 3 rows, with no added syncs. Six items wait on those numbers: r2 items 8 and 9A, r4 items 6 and 9,
  S1.4, S1.6, and items 8, 10 and 12 here.
- Worker: Opus medium. Worktree `autoengine-r5-timeline`. **C++ scope** (log only, ~120 lines, same class as
  `GGML_SYCL_MMID_STATS`).
- Files: `ggml/src/ggml-backend.cpp` (`ggml_backend_sched_compute_splits` :2239 and `ggml_backend_sched_copy_input` :2131:
  clock reads around the input loop, the synchronize, the copy and the compute call; one summary line per N graphs by row
  count, plus per-layer medians of `gpu_wait` and `d2h`; also the bytes and time of `sched_copy_experts` uploads per ubatch
  for item 12), switch `GGML_SCHED_TIMELINE=N`, default 0; `tools/` parser to JSON; `tests/test-sched-timeline.cpp`.
- Tests: CPU graph with a forced split: categories sum to the wall within 2 %; outputs bitwise equal at switch 0 vs 1.
- GPU check: no job of its own. It rides on the first Flash-Next job built from an image that carries it (the next master
  image, or 0721 / 0904 if their owners rebuild). Sum within 3 % of the per-token wall; decode within +-1 % of switch 0.
- Ship: merge on the tests plus one table of the gate numbers to the lead.

**5. 27B pass anatomy without per-op sync** - source: opus-1 #1
- Goal: no speed gain. About 37 of the 27B's 87 ms per pass are not weight traffic, and the only profile we have syncs after
  every op (it overstated the merged draft decode ten times). One VTune run on the live server path splits that remainder
  into small-kernel time, idle around exchanges and idle between the four decodes of a pass. That decides item 9 here, r1 #5
  step 2, r2 opus-1 #3, r3 #3 and r4 item 10 for decode.
- Worker: **r1-flagsweep-27b** (it owns the 0533 profile), else Opus medium, worktree `autoengine-r5-anatomy`. Script only.
- Files: new `tools/pass-anatomy.sh` (from `tools/moe-profile.sh`; `llama-server` with the 27B measured_best argv, VTune
  started paused, resumed after the first token, 256 tokens at 3.6K and at 32K), `tools/pass_anatomy.py`, report
  `research/R5-PASS-ANATOMY.md`. VTune is only in `llama-sycl:459ab1cd-combo-b50`: build a derived tag that copies it from
  there onto the master image; do not change the measured image. **Lead: keep that old image out of disk clean-ups.**
- GPU check: **one 27B job, <= 25 min**, no A/B.
- Output and rules (written before the run): GPU-busy share per card; kernel instances per pass by name with the top 20
  non-mat-vec kernels; count and time of memory copies and host waits; the four decode times and the gaps. >= 90 % busy:
  the remainder is kernels, rank item 9 and r3-27bfuse by the counts and close r1 #5 step 2. > 8 ms idle between decodes:
  r1 #5 step 2 meets its gate. > 6 ms idle next to exchange copies: size r4 item 10 for decode from it. Also report the ratio
  of synced to unsynced time per op class; it corrects every estimate built on prof-report.md.

**6. Whole small expert layers on GPU0 (flags plus a Rust class map)** - source: opus-3 #2
- Goal: GPU0 has about 10 GiB idle on Flash-Next. The 13 smallest expert layers among layers 0-25 (8.39 GiB) can follow
  their layer onto it with no `-ts` change: 24.6 % fewer CPU-expert bytes and 13 of 42 CPU hand-offs gone. Estimate: prefill
  +15-25 % (the ncm34 cell gave +15 % for 21.8 %), decode 0 to +10 %.
- **Gate for the GPU run: r3-mmidq2's verdict (job 0721).** All 13 layers have Q2_0 down tensors; without the Q2_0 grouped
  GEMM a 3-row verify pass on them waits on the host per expert, which would hide any decode gain. Code starts now.
- Worker: Opus medium. Worktree `autoengine-r5-gpulayers`. Flags and Rust only.
- Files: `rust/cachectl/src/lib.rs` (`classify` :55 / `class_ranges` :74: explicit CPU-layer set `--cpu-expert-layers`, so
  prewarm, residency, C1 drop and hygiene count the 13 layers as GPU experts), `rust/ae-plan/src/planner.rs` + `ae/planner.py`
  (one knob `expert_gpu_layers`; emits `-ot "blk\.(<layers 0-41 minus the set>)\.ffn_(gate|up|down)_exps=CPU"` in place of
  `--n-cpu-moe 42`; counts the set in GPU0's fit), `tools/live_run.py` `prewarm_for` (:254).
- Tests: cachectl golden test (exactly layers 1, 3, 5, 6, 7, 9, 10, 11, 13, 14, 16, 19, 25 = 8.39 GiB in `gpu_experts`);
  planner golden + parity.
- GPU check: one Flash-Next job, C1 ABAB, frozen vs cell, both on the mmidq2 image with `GGML_SYCL_MMID_Q2_0=1`, item 4's
  timeline on if merged: prefill @4K and @16K, decode short and @4K, G2 + smoke, GPU0 peak at `-c 65536`; then one fit128k.
- Ship: decode @4K >= +4 % in both pairs, **or** prefill >= +8 % in both pairs with decode within +-2 %; GPU0 headroom
  >= 1.5 GiB at 128K; G2 inside the A/A floor (GPU and CPU sum in different orders, so not identity); smoke >= 8.
- For the lead: this, the hot pin (r3 item 8) and the layout cells (r3 item 4) compete for the same GPU0 memory. Run this
  cell first; item 4's hand-off price then tells which use wins per GiB.

**7. Long-context yardstick on natural text** - source: opus-2 #4(a)
- Goal: no speed gain. The 128K rows on the claim sheet (27B 13.1, Flash-Next 10.1 t/s, acceptance 0.80) were measured on
  a prompt of random words with a "summarise" instruction, which ae-speed v1 avoids on purpose because it distorts drafting.
  A natural-text filler gives 128K numbers we can quote, and a fair base for items 3, 6 and 12 and for r4-fadpas.
- Worker: **autoengine** (owner of `ae/bench.py`), harness only.
- Files: `ae/bench.py` + `tools/fit128k.py`: filler from the MIT-licensed markdown in `engine/llama/docs` and the READMEs,
  fixed order, cut to the token target; arm 1 with the ae-speed v1 decode instruction, arm 2 with today's summary prompt;
  record acceptance and the needle result; an ae-speed `long` probe (v1.1) at 64K and 128K.
- Tests: the filler is deterministic and within 1 % of the token target; harness argv test.
- GPU check: one 27B 128K speed run (~8 min) and one Flash-Next 64K / 128K run, each on the next long-context job of that
  model (r4-fadpas's 27B job; r1-flagsweep-fn's fit128k). No job of its own.
- Not accepted from the paper: a new Flash-Next per-op profile job. **Job 0611 already profiles Flash-Next at 4K / 64K.**
  Add a 128K arm later only if 0611 and item 4 leave item 12's gate open.

**8. Row-invariance probe (no model)** - source: opus-3 #4, step 0 only
- Goal: no speed gain. Today a row's output bits depend on how many rows run with it, so the 27B is not greedy-stable across
  draft shapes (ITERATIONS 17:02Z) and every draft change needs two ABAB pairs. The probe lists which kernels cause it.
- Worker: the item 4 worker as its second part, or Opus medium. Worktree `autoengine-r5-rowinv`. Test code only.
- Files: `tests/test-backend-ops.cpp`: for MUL_MAT (each weight type the two models use, reorder on and off), MUL_MAT_ID
  and FLASH_ATTN_EXT, compare row 0 of an n-row case (n = 2..8) bitwise with the 1-row case, per switch setting
  (`GGML_SYCL_XMX_MAX_COLS`, `GGML_SYCL_BF16_NCOLS` 0/1/2, `GGML_SYCL_IQ4NL_NCOLS`, DNN on/off). Report, do not fail.
  I replaced the paper's new `tools/rowdiff` C++ tool with these cases: same answer, no new tool, no model load.
- GPU check: **one short job, no model** (<= 15 min), SYCL0 and SYCL1. CPU cases must show zero differences.
- Result rule: if the offenders are only paths that have a row-invariant alternative at equal speed (ncols templates),
  step 1 (switch `GGML_ROW_INVARIANT`, wiring only, C++ scope) becomes a wave 2 item with ship rule "24/24 identical text
  head on vs head off, decode within -1 %". If the XMX multi-column path is the offender, the switch is a test-only setting.

### Wave 2: start when the named gate is met

**9. 27B: quantise each shared activation once, and one mat-vec for alpha + beta** - source: opus-1 #2 (a), (b). Gate: item 5 shows the quantise kernels plus the 48-row q8_0 calls at >= 1.0 ms per pass per card.
- Same worker and branch as r3-27bfuse if it is still open (its ABAB carries both switches), else Opus medium, worktree
  `autoengine-r5-q8share`. **C++ scope**, stale-buffer class.
- Files: `ggml/src/ggml-sycl/ggml-sycl.cpp` (graph pre-pass in `ggml_backend_sycl_graph_compute` that groups MUL_MAT nodes
  with the same src1 bytes and q8_1 layout and no writer in between; lookup before the quantise at :3855 and in the fused
  entry points; switch `GGML_SYCL_Q8_SHARE`, default 0; value 2 quantises anyway and compares). Alpha + beta: start from the
  merged-tensor path the tree already has (`ssm_ba`, llama-arch.cpp:633; split config llama-model.cpp:628), not from a fresh
  port of r2-fnalias.
- Tests: tbo case with 3-4 MUL_MATs on one src1, mixed types and reorder states, n = 1, 3, 8, bitwise equal at switch 0 vs
  1 on both cards; the same with an in-place write between two consumers must not share; alpha / beta outputs compared
  bitwise with the unmerged pair **at 1 and 3 rows** (if 3 rows differ, the merge is judged on G2, not identity).
- Ship: greedy 3 x 512 byte-identical for the share switch; >= +1 % @4K in both pairs alone, or >= +1.5 % with r3-27bfuse;
  short decode not below -0.5 %; smoke >= 9. Estimate +1.2-1.8 %, so this is a small item: do not staff it before the gate.

**10. One wait per CPU hand-off** - source: opus-3 #5. Gate: item 4 shows a median `d2h` of >= 50 us per CPU split.
- Item 4's worker. **C++ scope**, ~50 lines. `ggml_backend_sched_compute_splits`: for a CPU split, enqueue
  `ggml_backend_tensor_get_async` for every device input (not views), then one synchronize per input backend, then today's
  loop for the rest. Switch `GGML_SCHED_COALESCE_D2H`, default 0. The CPU split still starts only after all inputs arrived.
- Ship: `tests/test-sched-coalesce.cpp` bitwise equal at switch 0 vs 1; Flash-Next identity; >= +1.5 % @4K in both rounds;
  timeline `d2h` per split at least halved. Estimate +1-3 %.

**11. Attention masks built on the GPU from row lengths** - source: opus-2 #3. Gate: the step 0 timer shows mask build plus upload at >= 2 % of a 128K ubatch, **and** the held oneDNN implicit-causal-mask probe (r4 item 12) has been run; or item 12 starts (it needs the op).
- Step 0 now, by r4-fadpas's worker in its 27B long-context job: restore the commented-out timer (llama-kv-cache.cpp:1967,
  :1991) behind `LLAMA_MASK_TIMING=1`, plus input bytes per ubatch.
- Then Opus medium, worktree `autoengine-r5-devmask`. **C++ scope** (a new small op `ggml_prefix_mask` on CPU and SYCL;
  `build_attn_inp_kq_mask`, `set_input_attn_mask`, `set_input_kpool` fill row lengths under a single-sequence, causal,
  in-order precondition and fall back otherwise; switch `LLAMA_DEV_MASK`, default 0).
- Ship: tbo PREFIX_MASK vs CPU on both cards; host test that the op's bytes equal today's mask; 27B greedy 3 x 512
  byte-identical; prefill >= +1 % @128K in both pairs. Estimate +1-3 % @128K. If the oneDNN probe wins, the 27B half is moot
  and only the Flash-Next pool mask remains.

**12. Flash-Next long prompts: one expert upload per 4,096 tokens, attention in 1,024-row chunks** - source: opus-2 #1. Gate: `-ub 4096` (r1 1(e), `e-ub4096` in r1-flagsweep-fn's order) gives >= +40 % prefill at 3.6K, or item 4 / job 0611 shows the expert upload at >= 50 % of a 1,024-token ubatch. Also after item 6 and r3-mmidq2 have verdicts, since both shrink the same upload.
- Worker: **Opus high.** Worktree `autoengine-r5-moebatch`. **C++ scope**, large: it restructures the attention graph of the
  hottest model file (`src/llama-graph.cpp` `build_attn_chunked`, `src/models/qwen4exp.cpp` `build_layer_attn` /
  `build_qsa_sel`, `src/llama-context.cpp`, `common/arg.cpp` `--attn-chunk`, `common/speculative.cpp`, planner).
- Ship: CPU test `tests/test-attn-chunk.cpp` bitwise equal to separate 1,024-row ubatches; prefill >= +30 % @63K and
  >= +20 % @16K in both pairs; 128K completes with GPU1 peak not above today's (needs item 3); decode within +-1 %; G2 inside
  the A/A floor; needle 3/3 @64K. The paper's +50-85 % rests on a fitted upload share: quote nothing before the gate.

**13. Hygiene that keeps pages until memory is needed** - source: opus-4 #2. Gate: r2-preload's 0612 verdict shows a preloaded cold 27B load still >= 2 s slower than the warm load (6.6-7.3 s). If preload reaches ~7 s cold, drop this.
- Opus medium, **C++ scope** (~20 lines wiring). `src/llama-mmap.cpp` `dontneed_fragment`: mode 2 = `MADV_COLD`, then
  `MADV_DONTNEED`, no `posix_fadvise`; `llama-model-loader.cpp:1863` picks the mode from `AE_LOAD_HYGIENE`.
- Verifier's caveat: `MADV_COLD` only acts on pages mapped by this process. If r2-preload moves the upload to plain reads,
  mode 2 does nothing and the pages stay as recently read, ahead of the expert pages. The residency gate catches it.
- Ship: `tests/test-mmap-hygiene.cpp` (mode 1 <= 1 % resident, mode 2 >= 99 %, equal RSS); one job <= 40 min shaped like
  0566: second 27B load <= 0.6x of mode 1 in both rounds, Flash-Next `cpu_experts` residency >= 0.95 and within 0.01 of
  mode 1, MemAvailable never below 18 GB, 27B greedy byte-identical. Estimate 27B restart -8 to -11 s.

## Corrections to running or accepted items (no new work)

- **r4 item 1(b), persistent driver cache: change the ship rule.** With hygiene on, request 1 is ~2.7-3.1 s, so "<= 0.4x of
  the no-volume start" cannot pass. New rule: (request 1 - request 2) at the kept-volume start <= 0.4x of the same
  difference at the no-volume start, on the 58 / 49-token pair. Expected gain now <= 1.5 s. For job 0906's owner.
- **r4 item 8, residency keeper: run it outside the container.** My r4 brief put it inside the Flash-Next container. The
  prewarmed pages are charged to the unit that prewarmed them (evalq or the live_run scope), not to the container, so a
  keeper inside would move them under the 50g limit that checkpoints grow into. Run it as a transient user unit
  (`systemd-run --user --unit ae-expert-hold -p MemoryMax=36G`), never in dev.slice. Same guards as before.
- **r4 item 4:** its Flash-Next argument ("checkpoints evict expert pages inside the 50g cgroup") holds only for pages
  the container faulted itself. Keep the checkpoint budget, but measure residency before claiming that effect.
- **r1 item 9, routed warm-up:** Flash-Next only, at most 1.5 s to win. First try one flags cell with warm-up on.
- **r2-preload (0612):** add a hygiene-on 27B -> 27B restart and report the second start.
- **r4 item 5(e):** also measure TTFT of a new chat after an unrelated one (opus-4 saw 360-413 ms slot wait on the 27B; I
  did not re-derive it). Step 0 in job 0710: add one 71-token and one 76-token prompt.
- **r1 opus-1 #5 step 1 (device top-k under tensor split): close.** Host sampling is about 1 % of a pass by opus-1's
  benchmark, and the 021b `-bs` row measured nothing because the backend sampler is refused under tensor split.
- **Unstaffed, lead's call:** the 27B draft-head trim (r1 #11; opus-1 estimates +3-4 %, blocked by the assert at
  ggml-backend-meta.cpp:1709), and the MTP n = 3 / p-min re-sweep on the reorder default (the -5 % of 041a is stale).

## Rejected or held (one line each)

- opus-1 #2(c) (split-K for small-row weights): held, not bit-identical and unsized until item 5.
- opus-2 #4(b) (new Flash-Next long-context profile job): rejected as a new job, 0611 already does 4K / 64K.
- opus-3 #3(b) (`MemoryLow=20G` on the user slice): rejected, a root host change, and under pressure it makes the kernel reclaim production (Kev, Laya, embeddings) first; owner-only if ever.
- opus-3 #3(a) (page-owner unit): not an item of its own; taken as the correction to r4 item 8.
- opus-3 #4 step 1 (`GGML_ROW_INVARIANT` switch): held behind item 8's list.
- opus-4 #1(c) as a default: only with an identity record per model (part of item 1, second commit).
- research-1 #1 (SPICE fetch-or-compute rule), #2 (DALI residual predictor), #4 (PreScope): rejected, the prefetch hint and predictors measured no gain here, no code is published, and no miss-cost number argues for them.
- research-1 #3 (EStream arena): no work item, a design note for the r3-mmidq2 worker at most.
- research-1 #5 (AMX for cold experts): rejected, this CPU (Core Ultra 9 285HX) has no AMX.
- research-1 #6 (DeltaNet sublayers as internal draft): rejected by its own source (acceptance ~0.02 on Qwen-style models).
- research-1 #7 (upstream "speculative decoding fix" for Arc): closed, a poor secondary source; R2-AUDITS read the 5 upstream ggml-sycl commits since our base.
- research-2 #1 (large-GRF mode): closed, auto large-GRF is already on (R2-AUDITS: 867 kernels at 256 GRF, no spills in hot decode kernels).
- research-2 #2 (ESIMD cache hints on weight loads): rejected, no measurement on this GPU family and the vendor guide says the defaults are best; 0-3 % at 128K is a guess.
- research-2 #3 (Linux 7.4 xe changes): rejected, host kernel change.
- research-2 #4 (system USM for big buffers): rejected, the switch is already in the fork and GPU reads of host pages run at link speed (GPU1 is on PCIe 4.0 x4), unfit for weights read every token.
- research-2 #4b (USM pool off): rejected, no argued gain.
- research-2 #5 (max single allocation audit): dropped, no config fails on it today.
- research-2 #6 (event flags on the exchange): nothing new beyond r4.

## Suggested seats

New Opus medium seats: item 1 (planctx), item 4 (timeline, then item 8), item 6 (gpulayers). Existing workers: item 2 and
item 7 autoengine, item 3 r1-flagsweep-fn (or a medium seat), item 5 r1-flagsweep-27b. **Opus high** only for item 12 when
its gate opens. Items 4, 9, 10, 11, 12 and 13 are C++ scope and need the lead's OK.

New GPU jobs in wave 1: item 5 (one 27B job <= 25 min), item 8 (no model, <= 15 min), item 6 (one Flash-Next job after
0721). Items 1 and 2 need none; items 3, 4 and 7 ride on queued jobs. By gain per GPU minute: 1 and 2 first (no GPU), then
3, 4 and 5 (each decides or unblocks other items), then 6. Every merge: tests, GPU check, quality gate, then a merge commit
to master.
