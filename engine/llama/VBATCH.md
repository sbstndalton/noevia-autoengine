# MTP verify batches through the SSD sink (branch `vbatch`)

Design: `research/VERIFY-BATCH-PLAN.md` (line numbers there are InferSSD's; the ported files are listed in
`SSD-PORT.md`). Planner crate: `rust/verify-batch` (C ABI `include/verify_batch.h`).

## Images

| tag | commit | contents | status |
|---|---|---|---|
| `autoengine-llama:94068b4-vbatch` | 94068b4 | ssdport fd1c917 + master + the 0-row sink fix below; no verify-batch code yet | built 07:05Z (evalq `0042-0180-ae-build-vbatch-0`, 406 s, rc 0; image sha256:362ca09de754) |
| `autoengine-llama:f3e72d7-vbatch` | f3e72d7 | + the decode-token fix (0b) + step 4 (engine multi-row, no caller yet) | built 08:31Z (evalq `0042-0188` rc 0; llama-context.cpp.o compiled after the fix; image sha256:c9fafe25446d). Test `0042-0187` PASS (decode-token rule, 1-token sequence admits then hits K/K). Smoke: `--help` 17 `ssd-` lines |
| `autoengine-llama:614f424-vbatch` | 614f424 | + step 2 (verify batches, rows mode) + step 6 (MTP experts), `LLAMA_AE_VERIFY_BATCH=ON` | build `0042-0183` rc 0 (375 s); image `0042-0185` 07:39Z rc 0, sha256:95ae2cfcace3. Smoke (no GPU): `--help` lists the 17 `ssd-` lines, `ldd -r libllama.so` no undefined symbols, `aeb_*` linked in |

## 0b. Fix: the sink never began a decode token (commit 3963a8b, also needed on ssdport)

GPU run 019a (`614f424-vbatch`, head off): decode 2.4 t/s vs 12.4 on InferSSD. The RAM cache stayed at token 0
with `decode=0` (no admission, no hits) and the SYCL tier never allocated (`tokens=0`). Cause: the ported
per-ubatch `begin` in `llama_context::process_ubatch` required `gtype == LLM_GRAPH_TYPE_DECODER`, InferSSD's decode
graph type. combo's `decode()` builds `LLM_GRAPH_TYPE_DEFAULT` for a default context (`ctx_type_to_graph_type`),
so every decode token ran the one-token sink node with the caches in their non-decode state. The ssdport tree
`fd1c917` has the same hook. Fix: `src/ssd/decode-token.h`:
- `llama_ssd_decode_token` accepts DEFAULT and DECODER graphs (not ENCODER or DECODER_MTP); the other one-token
  conditions are unchanged;
- `llama_ssd_decode_token_id` holds the token-id rule (positions, or the verify step counter).
Test (`test-ae-verify-batch`): the rule, the token ids, and a one-token decode sequence driven by them. It must admit
K experts on the first token and hit K of K on the next two.
Expected on the GPU after the fix: `[ssd_sycl_tier] event=allocated ...` and `event=first_gpu_launch` early in
decode. Periodic `event=report` lines then show `tokens` growing and `dev0_hits` > 0, and the
`[kimi_cpu_sink_cache]` lines show `decode=1` with hits. These sink lines are written to stderr; the llama INFO
lines (`[kimi_cpu_sink_phase]`, `[ae_verify_batch] max_tokens`, `[ae_mtp_experts]`) do not appear in this server's
log at its default verbosity (019a shows no `load_tensors` lines either).

## 0. Fix: 0-row MoE layer under the sink (commit 94068b4, cherry-pickable to ssdport)

GPU validation 018a aborted on the first request at `llama-graph.cpp: GGML_ASSERT(n_tokens >= 1)` in
`build_moe_ffn`. In `build_moe_ffn`, `n_tokens` is `cur->ne[1]`, and the combo graphs crop the last layer to the
ubatch's output rows (`ggml_get_rows(cur, inp_out_ids)`, e.g. `qwen4exp.cpp` `crop_before_nextn`). So a prompt ubatch
without outputs (every prompt chunk except the last) reaches the last MoE layer with 0 rows while `cpu_sink_prefill`
is set. Fix: with the sink active, a 0-row MoE layer returns `ggml_scale(cur, 0)`: an empty tensor of the FFN's
shape, with no sink node and no MUL_MAT_ID over the deferred experts. The sink branch also requires `n_tokens >= 1`.
Other hooks checked: the context hooks see `ubatch.n_tokens`, which is never 0. The prefill read-ahead planned by
layer n-2 for the cropped layer n-1 is dropped by the next call's `lookahead_handover` (planned layer mismatch).
Expected after the fix: prompt chunks run to completion. `[kimi_cpu_prefill_layer]` and `[kimi_cpu_prefill_sources]`
lines appear for layers with at least one row only, so the last layer is absent for chunks without outputs.

## How to enable (steps 2 and 6)

- Build: `-DLLAMA_AE_VERIFY_BATCH=ON` (default **OFF**: nothing of this is compiled, every hook keeps its InferSSD
  behaviour; with OFF the graph's decode bound stays 1). It needs `libverify_batch.a` and `verify_batch.h` in
  `LLAMA_AE_VERIFY_BATCH_DIR` (default `engine/llama/build-ae-rust/`, git-ignored). Make them on the host with
  `~/bin/devrun engine/build-vbatch-prep.sh`: it runs `cargo build --release --lib` in `rust/verify-batch` with an
  explicit `CARGO_TARGET_DIR` (the shim's `/srv/noevia-models/cargo-targets/<repo dir>`) and copies both files. Then
  build with `engine/build-vbatch.sh` inside the oneAPI image (= `build-ssdport.sh` plus the option, output
  `build-vbatch/`). Image: `engine/images/llama-ae.Dockerfile` with context `build-vbatch/`.
- Runtime, SSD sink contexts only (any `--ssd-*` source, `-np 1`):
  - `AE_VERIFY_MAX=<n>`: decode batches of 2..n tokens (MTP verify) go through the sink. Default 4. 0 or 1 turns it
    off: one-token decode as before, and a larger batch runs MUL_MAT_ID as before. Clamped to 16.
  - `AE_MTP_EXPERTS=sink|vram|ram|auto` places the MTP (nextn) layers' routed experts (`blk.<n_layer>.ffn_*_exps`)
    for the draft context. It applies only with `--defer-experts` and mmap. Unset or `sink`: deferred as before.
    See step 6 for the other modes.
  - Server: no flag. `llama_ssd_verify_commit` is called after every verify; it is a no-op without verify batches.

## Step 2: verify batches through the sink, row by row (interim correctness path)

What changed:
- Graph (`llama-graph.{h,cpp}`): `llm_graph_params.cpu_sink_decode_max` (= `AE_VERIFY_MAX`, 1 without the option;
  part of graph reuse). The sink branch in `build_moe_ffn` takes `cpu_sink_decode && 1 <= n_tokens <= max` (was
  `n_tokens == 1`). Its node has `decode_batch = n_tokens > 1`. `build_moe_prefetch_hint` builds the next-layer hint
  for decode batches up to max (one row per token). A hint whose row count differs from the layer's rows (an
  output-cropped layer) is not passed.
- Node (`src/ssd/cpu-runtime.h`, `llama_kimi_cpu_sink_compute`): a new `decode_batch` branch runs the layer as
  `ntokens` one-token sink runs in row order (`run_activation`, or `run` for SiTU). Each row's output is therefore
  bit-identical to that token decoded alone. Before row 0:
  - `aeb_plan` records the layer's routes into the open verify batch (for `aeb_commit`).
  - `aeb_prefetch` ranks the next layer's union over all rows' hints (weight a^t, at most 64). It goes to
    `kimi_cpu_sink_prefetch_hint`, so the prefetch readers read the next layer's union while this layer's rows run.
  - Before every row, `kimi_cpu_sink_decode_rows(layer, row, n)` is called.
  - The per-row stats are summed into the layer's.
- Sink (ported files, minimal and inert unless `decode_rows` is called):
  - `ggml-ssd/host/expert-cache.h`, `prepare`: a later row of a decode batch prepares the layer again within the RAM
    cache's token. It keeps the earlier rows' protection and reservations (no window/eviction pass), counts its own
    selections, then looks up and admits. Before, a second prepare of a layer within a token returned at once: no
    lookup, no admission, so later rows would have read everything from the drive. New `correct_heat(layer,
    expert, count)` subtracts selections (clamped at 0).
  - `ggml-cpu/ssd/cpu-sink.cpp`, `prefetch_drain`: during a batch the queued prefetch reads of layers
    `layer..layer+1` survive a row's drain when that row does not select them, because a later row may. Before, a
    drain dropped every queued read the run did not select. New C API `kimi_cpu_sink_decode_rows` and
    `kimi_cpu_sink_heat_correct` (`cpu-sink.h`), exported as CPU-backend procs (`ggml-cpu.cpp`) that the runtime
    resolves optionally. The `api_v2` table is unchanged.
- Context (`llama-context.{h,cpp}`):
  - A batch of up to max tokens in the decode phase is a sink decode token: `cpu_sink_cache_batch_decode`, no
    non-decode phase boundary, one `begin` per batch. Its rows must be one sequence with `pos >= 0`; otherwise
    `begin(decode=false)` runs as for any other batch.
  - With max > 1 the sink's token is a step counter (+1 per eligible decode batch, reset by any non-decode batch).
    The reason: a verify advances the position by its accepted rows and a checkpoint replay moves it back. With
    positions, the RAM cache's `next_token != token + 1` rule would release the whole cache after every verify, and
    the tier's consecutive-token state would break.
  - `aeb_begin(epoch, ntok)` opens each verify batch. A batch never committed is closed (all rows real) by the next
    decode batch.
  - The `n_tokens=... runs ggml's MUL_MAT_ID` warning only fires above max.
  - `llama_ssd_verify_commit(ctx, n_rows_accepted)` (`include/llama-ssd.h`) calls `aeb_commit` and drains
    `aeb_heat_correction` into `kimi_cpu_sink_heat_correct`. Result: RAM-cache heat keeps only the real rows'
    selections.
- Server (`server-context.cpp`): after `accepted` is known, `llama_ssd_verify_commit(ctx_tgt, n)`. The row count n
  is `accepted.size()` (row 0 plus the accepted drafts), 0 on a checkpoint restore (the replay re-decodes those
  rows), and all rows for a replayed batch.
- Test: `tests/ssd/test-ae-verify-batch.cpp` (target `test-ae-verify-batch`, EXCLUDE_FROM_ALL; script
  `engine/test-vbatch.sh` builds it CPU-only in the oneAPI image and runs it; the container needs `--memory` for a
  finite cgroup envelope). It uses a synthetic Q3_K pack (2 layers × 20 experts) and the production sink policy.
  A 3-row verify over 2 layers with overlapping experts must give:
  - every row bit-identical to its single-token run on a fresh sink;
  - layer-1 RAM-cache misses = |union| and hits + misses = routes;
  - a control run without `decode_rows` with 0 later-row hits;
  - heat correction applied, and the next token still bit-identical with K hits.
  The test helpers `tests/ssd/explicit-fixture-inputs.h` and `test-resources.h` are copied verbatim from InferSSD
  (Apache-2.0).

## Step 6: MTP head experts (`AE_MTP_EXPERTS`, tensor override)

The MTP draft context has no SSD sink, so its layer's experts ran MUL_MAT_ID over deferred (dropped) mmap pages.
Each draft step paged them back in from the drive.
- `src/ssd/model-source.cpp` (`llama_model_loader::ae_mtp_place`, called by `build_expert_tensor_index`;
  LLAMA_AE_VERIFY_BATCH builds only) decides for the layers `n_layer() .. n_layer_all-1`:
  - **override**: any `-ot/--override-tensor` pattern matching one of their expert tensors. They are kept (not
    deferred) and the override places them. This is the flag form a planner emits:
    `-ot 'blk\.48\.ffn_(up|gate|down)_exps=SYCL0'` for VRAM, or `=CPU` for RAM. Before, overrides on deferred
    experts were silently ignored.
  - `AE_MTP_EXPERTS=vram`: kept, ordinary weights on the layer's device (`-ngl` decides; on one card that is the
    GPU).
  - `AE_MTP_EXPERTS=ram`: kept, plain CPU buffer (mmap'ed, never repacked, pages not dropped).
  - `AE_MTP_EXPERTS=auto`: `aeb_mtp_policy(vram_free of the last GPU device, MemAvailable, bytes per expert,
    n_expert)` picks vram (block + 1.5 GiB free), ram (block + 18 GiB host reserve) or sink.
  - `sink` / unset: deferred, unchanged.
- `llama-model-loader.{h,cpp}`: kept experts leave the expert index (their pages are not dropped, they do not count
  as deferred bytes) and take the normal buffer-type path in `create_tensor` (`ram`: plain CPU buffer).
- VRAM placement allocates the block (about 1.6 GB on Flash-Next) at load, before the SSD tier sizes itself, so
  `--ssd-vram-budget auto` gets that much less.

## GPU validation (not run here; what to look for)

Same flags as SSD-PORT.md section 7 plus `--spec-type draft-mtp` (draft n = 2 gives 3-row verifies), with image
`autoengine-llama:614f424-vbatch`. Optional env: `AE_VERIFY_MAX`, `AE_MTP_EXPERTS`, `SSD_SYCL_TIER_VERIFY=1`.
- Load: `[ae_verify_batch] max_tokens=4 (AE_VERIFY_MAX unset, default 4) mode=rows` (only for the context with the
  SSD sink; the MTP draft context logs nothing of it). With `--defer-experts`:
  `[ae_mtp_experts] layers=48.. bytes=... placement=sink (deferred)` (or `placement=vram|ram|override ...
  vram_free=... ram_free=...`). With a kept placement the `defer expert mmap probe` deferred GiB drops by the MTP
  block and the block shows in that device's or CPU's model buffer.
- First verify: `[ae_verify_batch] layer=0 rows=3 slots=10 next_hint=N batch_calls=1 union_mean=U routes=30
  mode=rows`. N = the next layer's predicted union (<= 64). U should be about 21.7 (UNION-STATS.md). The line
  repeats every 4800 decode-batch layer calls (100 verifies of 48 layers), or every call with the trace channel.
- Never for 2..AE_VERIFY_MAX rows: `[kimi_cpu_sink] n_tokens=K in decode runs ggml's MUL_MAT_ID over the mapped
  experts`. It should appear only above the bound, or with `AE_VERIFY_MAX=1`, as before.
- No `[kimi_cpu_sink_phase] decode_active=0` between verifies (verify batches are decode tokens now), and no
  `[kimi_cpu_sink_cache] ... reason=release` churn during generation.
- Pass criteria:
  - greedy output identical to the same run with `AE_VERIFY_MAX=1` and to head-off. Each row is bit-identical to a
    one-token decode on the CPU side; GPU tier hits go through the same per-token engine path;
  - `SSD_SYCL_TIER_VERIFY=1` reports no mismatch;
  - the draft acceptance stats in the server's `draft acceptance` line are unchanged vs `AE_VERIFY_MAX=1`;
  - decode t/s vs `AE_VERIFY_MAX=1`. Rows mode saves the MUL_MAT_ID page-in of the mapped experts and keeps the RAM
    cache across verifies. It does not yet batch the union's reads, which is step 3.
- Failure signals: as SSD-PORT.md, plus `CPU sink layer=... failed` from a row and `[ae_verify_batch] heat
  correction failed`.

## Status of steps 3-5 (not implemented) and known gaps

- **Step 3 (grouped `decode_batch` mode)**: not done. `kimi_cpu_prefill_run_activation` / `stream_hybrid` start
  with prefill-phase transitions: `kimi_cpu_sink_cache_begin(0,0,false)`, then `vram.begin(0,0,false)` and
  `cache.begin(0,0,false)` in `stream_hybrid`, then the tier's `prepare_prefill` and the RAM cache's read-only
  `prepare_prefill_read`. A decode-batch mode must skip all of these and prepare in decode mode (tier lookups that
  pin hits, RAM admission), keeping the lookahead off. On SYCL the tier's prefill lane is NONE (step 5), so without
  step 5 a grouped verify would compute the tier's VRAM-held experts on the CPU, reading them from the drive. That
  is slower than rows mode, which serves them per row through the decode engine. Order: 4 -> 5 -> 3. The test
  harness and fixture in `tests/ssd/test-ae-verify-batch.cpp` are ready for its check: ntok=3 grouped vs three
  single runs, ssd bytes = union bytes.
- **Step 4 (decode_engine multi-row, commit f3e72d7)**: done in the engine (`ggml-sycl/ssd/decode-engine.{h,cpp}`), no caller yet.
  - `decode_engine(..., multi_row = true)` allows up to 32 hits and allocates one f32 input row and one Q8_1 row
    per hit.
  - `launch_rows(experts, row_of, count, rows, row_stride, n_rows, ...)` treats each (expert slot, token) pair as a
    hit. It copies hit i's token row into input row i on the host, quantizes all `count` rows with one
    `quantize_row_q8_1_sycl` call, and runs up/gate through `ggml_sycl_mul_mat_vec_q_id` with the per-hit src1
    stride (`q8_in_bytes_`, 0 before). Activation and down are the existing path.
  - Split a verify's GPU pairs into passes with `aeb_passes` (at most 32 pairs).
  - `launch` (decode) is unchanged in order and kernels, now via the shared `stage_ids`/`compute` helpers. The tier
    still builds its engines with `multi_row = false`, 16 hits: same allocations, same behaviour.
  - Check: compile only; no GPU here. The host reference for step 5 should be `verify_call` with a per-hit input
    row (`verify_input` becomes `[count][latent]` indexed by `row_of`).
- **Step 5 (SYCL `prefill_api` vector lane)**: not done. Design from reading the sink and the CUDA tier:
  - In `cpu-sink-vram.inc`, `prepare_prefill`, the sink uses the tier's prefill API only when `lane.engine != NONE`.
    The enum has only NONE and BATCHED, and "vector" is `lane.vector_tokens` inside BATCHED (CUDA:
    `vector_tokens = 1`, a pass of at most that many tokens runs the decode engine once per token). BATCHED also
    makes the sink plan RAM/SSD transients and stream SSD reads through the ring (`prefill_batched`,
    `streaming_ssd`).
  - So the SYCL lane must report `{BATCHED, vector_tokens = 4, in_place = 0, post_norm = 1}` only in the decode
    phase (the step-3 caller), and stay NONE in prefill, which must keep today's behaviour.
  - `prepare` pins the union's residents read-only (`table->hits` without admission, demand mask, no heat).
  - `launch` refuses `ntokens > 4` or any transient. It builds (slot, token) pairs from `route_request_index`,
    splits them into passes of at most 32 (`aeb_passes`, or in order), and calls `launch_rows` per device.
  - `finish` adds `weight * row` to the token-major output (it adds, it does not overwrite) and releases the pins.
  - `cancel` releases the pins.
- **Step 3**: in the grouped path add `decode_batch` to `kimi_cpu_sink_prefill_batch` (and a
  `kimi_cpu_prefill_run_activation` flag). With it set:
  - skip `kimi_cpu_sink_cache_begin(0,0,false)`, `reserve_accumulator`, `vram_phase_complete(false)`, and the
    `vram.begin`/`cache.begin(0,0,false)` and `lookahead_*` of `stream_hybrid`;
  - `select_prefill_transient` selects nothing, and `streaming_ssd` stays false;
  - run the RAM cache's decode `prepare` (lookups, admission, `decode_rows` heat) instead of
    `prepare_prefill_read`.
  The `tests/ssd/test-ae-verify-batch.cpp` fixture then checks grouped ntok=3 against three single runs bit for bit,
  and ssd bytes = union bytes. The slot-order reduce is the same in both paths (`reduce_tokens` starts from the first
  live slot's product, as decode's does).
- Tier heat: the SYCL slot table counts a layer's selections once per tier token (`l.observed != step`). In rows
  mode only row 0 adds tier heat (accepted drafts are under-counted, rejected ones never count), so no tier
  correction is applied. `aeb_heat_correction` corrects the RAM cache only.
- The prefetch's per-rank use statistics (`prefetch_check`) see each row's run of a layer, so they count up to n
  times per verify. This only skews the value rule that declines reads.
- A verify graph has `batched = true` in `graph_compute`, so it runs on `n_threads_batch` rather than the sink's
  `decode_threads` choice.
- `AE_MTP_EXPERTS=vram` follows the nextn layer's device assignment (`-ngl`). It does not force a device; use the
  override form for that.
