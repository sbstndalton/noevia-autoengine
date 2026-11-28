# Council r2: verified plan (verifier: Fable, 2026-11-14 ~10:45Z)

Inputs: council/r2/{opus-1..4,research-1..2}.md (all six DONE by 10:40Z).
What I checked myself: the cited code on autoengine master 00e214e (`engine/llama`, `rust/`), the 27B per-op profile
`agents/b50-link-runs/s3-iq4nl/prof+nl/prof-1.tsv`, the VTune summary of job 0504, `state/fit128k/server-flashnext.log`,
`state/live/frozen.json`, `rules.json`, the 0516 report in b50-lead.INBOX, and the GGUF headers of the Flash-Next
IQ3_XXS and its MTP draft (header-only read, no weights). I ran nothing on the GPUs, started no containers and queued no
jobs. I did not re-fetch the researchers' web sources and did not re-derive opus-4's load-time table from the logs.

**Rules for every brief**
- GPU work only through `~/noevia-work/evals/bin/evalq` (B50 lock, one model on the GPUs at a time, no 09:00-09:30Z
  jobs, one queued job per worker at a time). The queue holds ten r1 jobs right now, so **all r2 work is code-only
  until a worker's turn comes**.
- Speed runs wait for a 1-min load below 6 and are void if marked NOISY. Flash-Next speed A/Bs use C1 (drop + prewarm
  per run, interleaved ABAB, both pairs must agree).
- Image builds use master's build script (build.lock, `--cpuset-cpus 16-23 --cpu-shares 2`, own container name).
- Never stop or restart `noevia-*` containers. No host or kernel changes. Nothing in Nextcloud-synced folders.
- New logic in Rust. C++ only for ports and for wiring into existing code, every C++ change behind an env switch that
  defaults to off. Items marked **C++ scope** add logic to existing C++ and need the lead's OK on that point first.
- Quality: Flash-Next inside its A/A floor (top-1 0.989, KL 0.0008), smoke >= 8/10. 27B: greedy 3 x 512 byte-identical
  where the brief says "bit-identical", else G2 pass and smoke >= 9/10.
- Worker setup: worktree `~/noevia-work/autoengine-r2-<name>`, branch `r2-<name>` off current master unless stated,
  builds through `~/bin/devrun`, local commits, reports to `agents/b50-lead.INBOX.md`.
- Gains below are single-item estimates. They do not add up, and none may be quoted before its own ABAB.

## What the checks found

| Claim | Verdict |
|---|---|
| opus-3 #1: Flash-Next ships `hc_*_down` and `hc_*_inject` separately, adjacent in the file; the merged graph path exists | **Correct.** My header read: 0 merged tensors; 96 of 96 `inject` tensors are BF16 and start exactly at `down.offset + nbytes(down)`; 36 of 36 `ssm_beta` follow `ssm_alpha` the same way. `create_merged` and the one-matmul branch are at qwen4exp.cpp:254-259, 280, 368-377. |
| opus-3 #1: the 4-row inject mat-vec costs 48 us, as much as the 320-row down | Correct (VTune 0504: 0.153 s / 3,168 calls = 48.3 us; 0.159 s / 3,201 = 49.7 us). |
| opus-3 #1: "bit-identical" | Only shown for 1-row decode (per-row DMMV). With the head on, 3-row verify goes through the oneDNN GEMM, where a 324-row call need not match 320 + 4 bit for bit. The head-on gate is the A/A floor. The MTP draft file's own pair is Q6_K + Q4_K, so it cannot be aliased. |
| opus-1 #3: "Flash-Next trunk is already merged" | Wrong (see above). The code path exists, the file does not use it. |
| opus-1 #5: qwen4exp draft-head trim | Correct, and **already done**: r1-flagsweep-fn commit 5f7a396 (image `5f7a396-trim`), A/B queued in its `de` job. Not a new item. |
| opus-1 #1: three MTP decodes per round, catch-up in `process()` | Correct (speculative.cpp:1701-1790 catch-up decode, :1904-1910 draft decode; the TODO is at server-context.cpp:4806 and :3956, not :4803). |
| opus-1 #2: `s_slot_rev` rebuilt per layer as ARANGE + SCALE + CAST | Correct (llama-graph.cpp:4347-4349; profile: CONCAT 25.1 us, SET_ROWS rows3 13.2 us, ARANGE 6.2 us, 4,560 calls each per 80 passes). |
| opus-1 #4: relay does two host memcpys per exchange | Correct (xchg.rs:258-259 on master; the paper's line numbers are from before the linkstall merge). The gain is 0.8-1.5 ms on a flag that is still off. |
| opus-2 #1: no SYCL kernel for `GGML_OP_TOP_K_MASK`, so the fused QSA mask is disabled | Correct (server-flashnext.log:10-15 for layers 3 and 48; no `TOP_K_MASK` in ggml-sycl; CUDA kernel `ggml-cuda/top-k-mask.cu`, 141 lines, is in the tree; tests at test-backend-ops.cpp:10644-10651). |
| opus-2 #3: checkpoints are created only during prompt processing | Correct (one `create_checkpoint` call, server-context.cpp:4639). Whether clients actually cause the mismatch is unmeasured; the paper says so. |
| opus-2 #5: MTP context uses a full-length KV | Correct (llama-model.cpp:3181, 3272-3289 pass `hparams.n_swa`, which is 0 for both models). Not checked: that a plain `llama_kv_cache` with `n_swa` set frees out-of-window cells, as the iswa wrapper does. The worker must confirm this first. |
| opus-3 #3: `.cpy_tensor_async = NULL` in ggml-sycl; CUDA `moe-weighted-reduction` exists, SYCL has none | Correct (ggml-sycl.cpp:7367; `ggml-cuda/moe-weighted-reduction.cu`). |
| opus-3 #4: IQ4_NL CPU experts are repacked into anonymous memory and their file pages stay cached | Code path correct (loader :1357-1360 selects the CPU extra buffer type; repack.cpp:5077-5081 and :5213; hygiene only drops non-host buffers, :1863; frozen flags have no `--no-repack`). The header shows 18 IQ4_NL down layers in total; I did not recount the 13 below layer 42. Not yet seen in a load log, so step 0 of item 2 confirms it. |
| opus-4 evidence 4: `AE_LOAD_HYGIENE=1` measured +6 % @4K and 4-7x fewer faults, never adopted | Correct, with a limit: 0516 ran with the lock and `--cache-ram 0`. Neither frozen.json nor rules.json sets the switch. The no-lock config needs its own A/B. |
| opus-4 evidence 5: `ae-launch` emits no prewarm, docker_args or `--cache-ram` | Correct for the code (ae-launch main.rs:71-88; both measured_best entries have no `extra_args`). Not verified: that production (`noevia-inference-llama-1`, the other session's) is launched through `ae-launch`. |
| research-2 #1 (persistent NEO/SYCL kernel cache) | Duplicate of r1 item 9, which already names the volume and both env pairs. |
| research-2 #2 (in-order queues, discarded events) | Open. No `in_order` literal in `ggml-sycl/*.cpp` or `*.hpp`; the queues come from the dpct helper. Needs the audit in item 12. |
| research-1 #2, #3 | Duplicates of r1 item 10 (pinned, overlapped upload) and r1 item 8 (dynamic CPU expert split). |
| research-1 #6 (PR #29809 doubles MXFP4 MoE decode) | Unverified blog, and MXFP4 is not one of our formats. Only the upstream diff check survives (item 12). |

## Accepted items, ranked by gain per effort

### Wave 1: start coding now (GPU checks when the queue allows)

**1. Flash-Next: alias-merge `hc down + inject` and `ssm alpha + beta` at load** - source: opus-3 #1
- Goal: one mat-vec instead of two for 96 + 36 tensor pairs per token, with no weight copy. Expected +5-6 % decode
  with the head off (4.6-5.1 ms of ~86 ms), at least +4 % @4K with the head on.
- Worker: Opus medium. Worktree `autoengine-r2-fnalias`.
- Files: `src/llama-model-loader.cpp` (after `weights_map` is built: `alias_concat(a, b, merged)` when same file,
  type, `ne[0]` and `b.offs == a.offs + nbytes(a)`; keep the tensor-count and byte totals right);
  `src/models/qwen4exp.cpp` (`load_tensors` calls it for both pairs; the alpha/beta alias has alpha first, so swap
  the two view offsets at ~:1108); `src/llama-arch.cpp` (alias tensor name). Skip under `-sm tensor`. Switch
  `LLAMA_ALIAS_MERGE`, default off. C++ wiring onto the model's existing merged path.
- Tests: test-backend-ops MUL_MAT bf16, m = 324 vs 320 and 4 on the same input, k 10240, n 1..3: rows bitwise equal
  at n = 1 on SYCL0 and SYCL1 (report n = 2, 3). Load log `aliased 96 hc down+inject, 36 alpha+beta`; VRAM per card
  within 1 MiB of off.
- GPU check: greedy 256 tokens on the 37-47-token prompt set that 0517 showed identical across launches, alias 0 vs
  1, head off: byte-identical text and logprobs. Then C1 ABAB @4K and short, head on.
- Ship: >= +3 % @4K in both pairs, head-on quality inside the A/A floor, smoke >= 8.

**2. Load hygiene as the default, plus the repacked-expert double cache** - source: opus-4 #2, opus-3 #4
- Goal: stop a 27B session from holding 17.7 GB of dead page cache over Flash-Next's experts, drop the uploaded
  tensors' file pages on Flash-Next (0516: +6 % @4K, 4-7x fewer faults, with the lock), and free the ~5.7 GiB of
  file pages behind the repacked IQ4_NL experts.
- Worker: Opus medium. Worktree `autoengine-r2-hygiene`.
- Files: `rules.json` measured_best env `AE_LOAD_HYGIENE=1` for both models; `rust/ae-plan/src/planner.rs`
  `base_config` env plus Python parity; `tools/live_run.py` (drop the GPU-class ranges when a model's container
  exits); `src/llama-model-loader.cpp:1862-1865` (under the same switch, drop file pages after any copy out of the
  mapping, not only for non-host buffers; log `repack: N tensors, X GiB anonymous`); `rust/cachectl/src/lib.rs`
  (class `cpu_repacked`, skipped by prewarm and residency; mirror the AVX2 repack predicate unless the plan says
  `--no-repack`); `tools/g0_report.py`. Do not edit `state/live/frozen.json`.
- Tests: Rust unit test for the new class on the real Flash-Next header; planner parity suite.
- GPU check, in this order: (0) one Flash-Next load with default logging: is there a CPU_REPACK buffer of about
  5.7 GiB? If not, drop the repack half. (a) Flash-Next C1 ABAB hygiene 0 vs 1, no lock. (b) Switch sequence twice
  per arm: prewarm Flash-Next, run the 27B with hygiene 0 vs 1, stop it, read `cachectl residency --class
  cpu_experts`, start Flash-Next with no new prewarm. (c) 27B greedy 3 x 512 byte-identical and its cold load time
  (no `MAP_POPULATE` may slow the cold load until item 4 lands).
- Ship: (a) @4K >= +3 % in both pairs, or faults <= 0.5x at equal speed; (b) residency after the 27B >= 0.95 and
  Flash-Next @4K within 3 % of a freshly prewarmed run; (c) identical. The 27B half ships only together with item 4
  if its cold load gets slower.

**3. Flash-Next: SYCL port of the fused QSA top-k mask kernel** - source: opus-2 #1
- Goal: replace about 24 fallback kernels per QSA layer (12 layers per pass) with `fill` + one kernel, and stop
  materialising the mask twice. Expected +1.5-2.5 % decode, and 281 MB less compute buffer per card at 128K with
  `-ub 1024` (1.1 GB at `-ub 4096`). GPU1 has 1.0 GiB headroom at 128K, so the VRAM is the main prize: it unblocks
  item 7 and r1 items 1(e) and 10 at long context.
- Worker: Opus medium. Worktree `autoengine-r2-topkmask`. This is a port of `ggml-cuda/top-k-mask.cu` (MIT).
- Files: new `ggml/src/ggml-sycl/top-k-mask.{cpp,hpp}` (one work-group per dst row, same liveness and bounds checks,
  F16 and F32); `ggml-sycl.cpp` (`ggml_sycl_supports_op` and the compute switch, behind `GGML_SYCL_TOP_K_MASK`,
  default 0 = supports_op false = today's fallback); `tests/test-backend-ops.cpp` (add n_kv 65536, kpool 48,
  n_top 42, extra 47, rows 3 and 1024).
- Tests: test-backend-ops `-o TOP_K_MASK` on SYCL0 and SYCL1, all cases OK for F16 and F32.
- GPU check: load log has no "fused top-k mask not supported" line; SYCL1 compute buffer at `-c 135168 -ub 1024`
  about 270 MB smaller; C1 ABAB @4K and 64K.
- Ship: tests all OK, and either @4K >= +1 % in both pairs or the VRAM saving confirmed with @4K within noise.
  Quality at the A/A floor.

**4. Cold load: read the GPU-bound bytes ahead, and time the load loop** - source: opus-4 #1, #3 step 0
- Goal: 27B cold load 16.8 s -> about 7 s, Flash-Next 18.5 s -> 6-7 s, by reading the non-CPU classes and the draft
  GGUF with N threads while the container starts. Plus one log line that splits the warm floor (6.5 s / 5 s).
- Worker: Opus medium (the r1-coldstart worker after its item merges, since it owns `prewarm_plan`). Branch
  `r2-preload` off r1-coldstart.
- Files: `rust/cachectl/src/lib.rs` (`preload_plan(gguf, n_cpu_moe, extra_files)`: GPU classes in tensor-table
  order, then the draft file); `rust/cachectl/src/bin/cachectl.rs` (`preload --threads --draft`, json out, under
  `ionice -c3`, at most 8 threads); `rust/ae-plan/src/planner.rs` (`start.preload`); `tools/live_run.py`, `ae/c1.py`
  (start preload with the container, CPU-expert prewarm after it); `src/llama-model-loader.cpp` `load_all_data`
  (`AE_LOAD_TIMING=1`: seconds in mmap setup and in the upload loop, bytes per device, staging waits; log only).
- Tests: unit test that `preload_plan` covers every non-CPU-class byte of the Flash-Next header once and none of the
  CPU experts or the PLE table; on the 27B header it covers the whole data section.
- GPU check: one job per model, ABAB with `cachectl drop` of the file before each run, today vs preload.
- Ship: `loading -> initializing` <= 0.5x in both pairs; 27B 8 x 256 greedy identical; Flash-Next inside the floor.
  Compare with r1 2(e) `dio` on the 27B and keep the faster one.

**5. One MTP decode fewer per round: merge the catch-up with draft step 1 (C++ scope, risky)** - source: opus-1 #1
- Goal: 3 MTP decodes per spec round -> 2. Expected 27B +2.2-3.6 % (1.9-3.0 ms of 86 ms); Flash-Next +2-4 % as an
  estimate that needs r1 item 2's Flash-Next profile. The verify stays exact, so greedy output cannot change.
- Worker: Opus **high** (position and `pending_h` bookkeeping, checkpoint restore). Worktree `autoengine-r2-mtpmerge`.
- Files: `common/speculative.cpp` (`common_speculative_impl_draft_mtp::process` stores the batch and h rows in
  merged mode; `draft` builds one batch of the accepted rows plus the draft-1 row); `tools/server/server-context.cpp`
  only if the acceptance count is needed earlier. Switch `LLAMA_MTP_MERGED_CATCHUP`, default off. Prompt batches and
  image chunks keep today's path.
- Tests: decode counter 3.0 -> 2.0 per pass; cancel mid-generation and a 32K prompt followed by a short request give
  the same text as switch 0; p-min on (variable draft length).
- GPU check: 27B greedy 3 x 512 byte-identical switch 0 vs 1; acceptance within +-0.02 on prose and code; 27B ABAB
  @4K; then Flash-Next C1 ABAB.
- Ship: >= +2 % @4K in both pairs on the 27B, smoke >= 9, G2 pass. Flash-Next ships separately on its own ABAB.

### Wave 2: start when the named gate is met

**6. 27B DeltaNet: slot order as a graph input** - source: opus-1 #2(a). Gate: fold into r1 item 12's worker.
- Goal: remove 3 x 48 tiny launches per pass (0.87 ms profiled, about 0.4-0.6 ms real). Too small for its own ABAB,
  so it ships in the same branch and ABAB as r1 item 12 (state GET_ROWS fold).
- Files: `src/llama-graph.cpp` `build_conv_state_store` (:4347-4349), `src/llama-graph.h` `llm_graph_input_rs`.
  Switch `LLAMA_RS_SLOT_INPUT`.
- Ship: greedy 3 x 512 byte-identical with MTP on; ARANGE and the rows1 CPY gone from the profile; the combined
  branch >= +1.5 % @4K in both pairs.

**7. Flash-Next: context-aware ubatch** - source: opus-2 #2. Gate: r1 1(e) shows `-ub 4096` >= +15 % prefill, and item 3 is in.
- Goal: keep the `-ub 4096` prefill gain for prompts up to 32K without giving up 128K (n_ubatch x n_kv held constant).
- Worker: Opus medium. Worktree `autoengine-r2-ubkv`. C++ scope.
- Files: `src/llama-context.cpp` (decode: effective ubatch; `sched_reserve`: reserve both corners),
  `src/llama-memory-hybrid-idx.cpp` (`init_full` with an n_kv cap), `common/speculative.cpp` (`n_batch_tgt` must see
  the effective size), rules.json for Flash-Next. Switch `LLAMA_UBATCH_KV_BUDGET`.
- Ship: prefill >= +15 % at 4K-32K in both pairs, fit128k completes, GPU1 peak <= today + 100 MB, decode within +-1 %.

**8. Run the shared expert on the GPU while the CPU runs the routed experts (C++ scope, risky)** - source: opus-3 #2. Gate: item 1's profile shows the shared-expert chain at >= 1.5 ms per token.
- Goal: +2-3 % Flash-Next decode (estimate) by moving the nodes that do not depend on the CPU split in front of it.
- Worker: Opus **high** (scheduler split bookkeeping). Worktree `autoengine-r2-hoist`.
- Files: `ggml/src/ggml-backend.cpp` (`ggml_backend_sched_split_graph`, reuse `ggml_backend_sched_prefetch_inputs`),
  new `tests/test-sched-hoist.cpp`. Switch `GGML_SCHED_HOIST`.
- Ship: outputs bitwise equal hoist 0 vs 1 in the new test and on the identity prompt set; C1 ABAB >= +2 % @4K.

**9. Flash-Next: SYCL port of the MoE weighted reduction; async host copies only if measured** - source: opus-3 #3
- Part B (port of `ggml-cuda/moe-weighted-reduction.cu`, MIT): about 6 small kernels per MoE layer -> 1, ~1 ms per
  token. Opus medium, worktree `autoengine-r2-moereduce`, switch `GGML_SYCL_MOE_REDUCE`, no FMA contraction so the
  result stays byte-equal. Ships with another Flash-Next item's ABAB if it cannot reach +2 % alone.
- Part A (`cpy_tensor_async` for host buffers) is **held**: stale-data class, and it goes ahead only if a timeline
  shows wall minus GPU kernel time minus CPU-split time >= 3 ms per token.

**10. Windowed attention for the MTP draft head** - source: opus-2 #5. Gate: r1 item 6 has its verdict.
- Goal: 27B decode @128K +4-6 %, 0.25 GiB less VRAM per card. Output is exact by construction; acceptance is the risk.
- Worker: Opus medium. Worktree `autoengine-r2-mtpwin`. First confirm in code that a plain `llama_kv_cache` with
  `n_swa` frees out-of-window cells; if not, stop and report.
- Files: `src/llama-model.cpp` MTP memory creation (:3181, :3272), cparams in `src/llama-context.cpp`. Switch
  `LLAMA_MTP_WINDOW` (8192 / 16384), default off.
- Ship: >= +3 % @128K in both pairs; acceptance within -0.02 on a 64K copy prompt and a 64K code-edit prompt; 27B
  greedy 3 x 512 byte-identical. Flash-Next is likely "off" (its acceptance rises with context).

**11. Multi-turn TTFT: measure the re-prefill of generated tokens first** - source: opus-2 #3
- Stage 0 only for now: one evalq job per model replaying a QA-named 5-turn transcript (reasoning on, 2 tool calls)
  with `tools/multislot.py` and `--slots-debug`; log `prompt_n` against the truly new tokens.
- Build the generation-time checkpoints (`server-context.cpp`, `--ctx-checkpoints-gen`, `--ctx-checkpoints-mib`)
  only if `prompt_n` exceeds the new tokens by >= 300 on at least 2 of 5 turns. Then Opus medium, C++ scope.

**12. Small audits and probes (no model load)** - source: research-2 #2, #4, #5; research-1 #6; research-2 #3
- One Sonnet medium worker, worktree `autoengine-r2-audits`, a report in `research/R2-AUDITS.md`:
  (a) which SYCL queues are in-order and where events are kept but never waited on (dpct helper and ggml-sycl);
  (b) query-only Rust probe in `rust/b50-link`: does the B50 expose a copy-only command queue group? This decides
  r1 item 10's design before it is coded;
  (c) `git log` of `llama-upstream` for `ggml/src/ggml-sycl` since our base: anything for MUL_MAT_ID we lack;
  (d) offline spill and sub-group report for the hottest AOT kernels, if the build image can produce it.
- Hand to r1-flagsweep-27b as one more cell: 27B prefill at `-ub 2048 -b 2048`. Expect little: the profile shows
  the exchange cost is linear in bytes (11.8 MB = 3.0 ms, 21.0 MB = 5.45 ms).

**13. Router launch parity in `ae-launch`** - source: opus-4 #4. Gate: items 2 and 4 merged.
- Goal: every launch runs the measured start sequence (preload, prewarm, hygiene, docker_args, `--cache-ram`).
- Worker: Opus medium. Worktree `autoengine-r2-launch`. Rust only.
- Files: `rust/ae-launch/src/main.rs`, `rust/ae-plan/src/planner.rs`, `ae/loop.py`, `tests/test_rust_launch.py`
  (argv byte-identical without a `start` block; golden test against frozen.json with one).
- Limit: code and tests only. No production config gets a `start` block until the other session's router owner
  agrees in `agents/inbox.md`.

**14. PLE lookup pages marked cold after use** - source: opus-3 #5. Gate: item 2 shipped (it changes the slack).
- `src/llama-impl.cpp` (`llama_cool_rows`, `MADV_COLD` on our own mapping), `src/models/qwen4exp.cpp`. Switch
  `LLAMA_PLE_COOL`. Ship only if expert residency after 4 x 32K prompts is >= 0.98 against a measured drop without.

**15. Parallel per-device upload at load** - source: opus-4 #3 step 1. Gate: item 4's timing line shows the upload loop is >= 50 % of the warm floor.

## Rejected or held (one line each)

- opus-1 #5 (qwen4exp draft-head trim): not new, r1-flagsweep-fn already built it (5f7a396) and has its A/B queued.
- opus-1 #2(b) (fused conv + slot-store kernel): held, a new SYCL kernel for about 1.2 ms; revisit after item 6 and r1 item 12 are measured.
- opus-1 #2(c) (l2 norm inside the GDN kernel): rejected for now, changes output for under 1 %.
- opus-1 #3 (same-input mat-vec pairs on the 27B): held, three new pair-kernel variants for +1.2-1.9 %; do the GGUF pair count first and wait for iq4glu, which edits the same dispatch.
- opus-1 #4 (relay without the host copy): held, at most 1.5 ms on a flag that is still off, and it rests on an unproven driver import across two contexts; the probe may ride along with item 12(b).
- opus-2 #4 (implicit causal mask in oneDNN SDPA): held, +1.5-5 % of 128K prefill only, and its own gate (FA + input upload >= 15 % at 128K) waits for r1 item 2(a).
- opus-3 #3 part A (async host copies): held, see item 9.
- opus-3 #4(d) (`--no-repack` instead of repack): held until r1 item 8's CPU microbenchmark has the IQ4_NL numbers; it changes summation order.
- opus-3 note (split-K BF16 kernel below 1,024 rows): held, not bit-identical, and bf16nc is still unmeasured.
- opus-4 #5 (draft borrows the target's head): held behind the trim A/B; if the trim ships it saves less, and it shares tensors across two models for memory only.
- research-1 #1 (atomic-counter persistent MoE kernel): rejected, vendor claim with no source or licence, and GPU expert GEMM is not Flash-Next's decode bottleneck.
- research-1 #2 (ring-buffer stream loading): duplicate of r1 item 10.
- research-1 #3 (per-expert barriers, chunked CPU scheduling): duplicate of r1 item 8.
- research-1 #4 (DALI prefetch, greedy placement, windowed score): rejected, b50-prefetch measured that the live config reads nothing from the SSD once warm; (b) and (c) are backlog S1.4 and S1.8.
- research-1 #5 (ik_llama R4 repack for IQ3_XXS): held, a new AVX2 kernel plus a load-time repack of about 28 GB of experts; needs r1 item 8's per-type CPU numbers before anyone sizes it.
- research-1 #6 (PR #29809): rejected as a port, unverified and for a format we do not run; the upstream diff is item 12(c).
- research-1 #7 (HybriMoE same-layer overlap): covered by item 8.
- research-2 #1 (persistent kernel cache): duplicate of r1 item 9.
- research-2 #3 (ubatch re-sweep): Flash-Next part is r1 1(e); the 27B cell goes to r1-flagsweep-27b (item 12).
- research-2 #6 (UR command buffers): rejected by its author, step 021 already measured graph replay at zero gain.

## Suggested seats

Wave 1 is five code-first briefs: items 1-4 at Opus medium, item 5 at Opus high. Item 12 is a Sonnet medium side
task with no GPU model load. Items 1, 2 and 3 can share one Flash-Next image build and one identity job if their
workers agree on a merge order (1, then 3, then 2). Start wave 2 items as their gates clear, in the listed order.
Every merge: tests, GPU check, quality gate, then a merge commit to master.
