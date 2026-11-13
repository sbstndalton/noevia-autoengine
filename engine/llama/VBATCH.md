# MTP verify batches through the SSD sink (branch `vbatch`)

Design: `research/VERIFY-BATCH-PLAN.md` (line numbers there are InferSSD's; the ported files are listed in
`SSD-PORT.md`). Planner crate: `rust/verify-batch` (C ABI `include/verify_batch.h`).

## Images

| tag | commit | contents | status |
|---|---|---|---|
| `autoengine-llama:bf05bb7-ring` | bf05bb7 (ring commit b2e7b91) | + the optional b50-link upload ring (`GGML_SYCL_B50LINK_RING=1`), `/app/libb50link.so` (c5967da, from `/srv/noevia-models/b50-link/shim/`; 7 `b50l_ring_*` symbols) | built 15:42Z (evalq `0042-0436` rc 0, 240 s; image sha256:367225da5658). Only new warning: `missing field 'ring_uploads' initializer` (benign). GPU validation pending |
| `autoengine-llama:94068b4-vbatch` | 94068b4 | ssdport fd1c917 + master + the 0-row sink fix below; no verify-batch code yet | built 07:05Z (evalq `0042-0180-ae-build-vbatch-0`, 406 s, rc 0; image sha256:362ca09de754) |
| `autoengine-llama:7143f8b-vbatch` | 7143f8b | + step 3 (union mode, `AE_VERIFY_MODE=union`; default stays rows) + step 5 (SYCL decode-batch lane) | built 11:12Z (evalq `0042-0414` rc 0, 225 s; cpu-sink, cpu-prefill, sycl-tier, llama-context objects recompiled; image sha256:843b15f871dc). Test `0042-0409` PASS (rows + union cases, planner = aeb_plan). GPU validation pending |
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

## Step 4: decode_engine multi-row (commit f3e72d7)

In the engine (`ggml-sycl/ssd/decode-engine.{h,cpp}`); its caller is step 5's lane.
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

## Steps 5 and 3: union mode (`AE_VERIFY_MODE=union`)

Enable: same build (`-DLLAMA_AE_VERIFY_BATCH=ON`, libverify_batch.a rebuilt by `engine/build-vbatch-prep.sh`), then
`AE_VERIFY_MODE=union` at runtime (unset, empty or `rows`: step 2's rows mode, the default until GPU validation; an
unknown value logs a warning and keeps rows). `AE_VERIFY_MAX` bounds the batch as before.

### Step 5: the SYCL tier's decode-batch lane (`ggml-sycl/ssd/sycl-tier.cpp`, ported from the CUDA tier)

`kimi_vram_prefill_api` entries, ported from `ggml-cuda/ssd/vram-tier.cpp` (`prepare_prefill`, `lane`,
`launch_prefill`, `finish_prefill`, `cancel_prefill`, and `run_prefill_worker`'s vector engine), decode phase only:
- `lane`: `{BATCHED, vector_tokens = 4, in_place = 0, post_norm = 1}` while a decode layer is open (tier active, its
  decode prepare in flight, a format the engines serve); NONE otherwise, so prefill keeps today's behaviour (the sink
  cancels and computes everything on the CPU). `transient_available` stays 0; seeds stay no-ops.
- `prepare` (`prepare_batch`): the union, after the sink's decode prepare of row 0 for the same layer (else it
  throws). Each union member the tier holds (valid slot, a device with an engine) gets its global slot; the ones row 0's
  prepare did not already lock are locked read-only (no heat, no admission). In the prefill phase: all -1, as before.
  A union without residents leaves nothing prepared.
- `launch` (`launch_batch`): refuses any transient, more than 4 x 16 routes, a launch without its prepare. Builds the
  (slot, token) pairs of resident routes in route order, splits each device's into passes of at most 32, and queues
  each device's first pass on a multi-row decode engine (`decode_engine(..., 32, multi_row = true)`, made per format and
  device at first use; the decode engines keep `multi_row = false`, 16 hits). Inputs and post norm are copied.
- `finish` (`finish_batch`): runs each device's remaining passes in turn, then adds each pair's row (post-normed as
  `kimi_cpu_sink_normalize_expert` does, then the separately rounded weight multiply) into the token-major output in
  route order (adds, never overwrites), unpins, reports stats (`resident_experts/routes`, `gpu_fit_us`). The layer's
  decode finish (`api->finish`, no decode launch) follows and closes row 0's hits and admissions.
- `cancel`: waits for launched passes, unpins.
- `SSD_SYCL_TIER_VERIFY=1` also checks batch passes (per-hit input rows): lines end in `path=batch` (decode: `path=decode`).
- Periodic `[ssd_sycl_tier] event=report` lines gain `batch_layers batch_routes batch_passes batch_pinned batch_us`; the
  first lane launch logs `[ssd_sycl_tier] event=first_batch_launch layer=.. tokens=.. slots=1 pairs=.. passes=..`.

### Step 3: decode-batch mode of the grouped CPU path

- Rust: `aeb_verify_mode` (`src/mode.rs`, `AE_VERIFY_MODE` parsing). The union, route indices and per-member row
  counts come from `aeb_plan` (held = NULL: first appearance, row 0's experts first).
- Runtime (`src/ssd/cpu-runtime.h`, decode-batch node, union mode): `aeb_plan`, the next layer's `aeb_prefetch` union
  as the sink's prefetch hint, then one call of the new CPU proc `kimi_cpu_prefill_run_decode_batch`
  (`cpu-prefill.h`, exported via `ggml_backend_reg_get_proc_address`; without it the batch stays row by row). No
  `decode_rows`. Log every 4800 union calls (or with the trace channel):
  `[ae_verify_batch] layer=0 rows=3 slots=10 mode=union union=U ssd_experts=.. ssd_bytes=.. ram_experts=.. gpu_experts=..
  gpu_routes=.. union_calls=1 mean_union=.. mean_ssd_experts=.. mean_ram_experts=.. mean_gpu_experts=.. mean_gpu_routes=..`.
- `cpu-prefill.cpp`: the union's groups in `aeb_plan` order (each route checked against it); none of the prefill-phase
  switches (`cache_begin(0,0,false)`, `reserve_accumulator`, `vram_phase_complete(false)`); `batch.decode_batch`. The
  reduce sums every route of a token in slot order from the first live one, GPU routes included (`gpu_route`/`gpu_rows`),
  so each row is bit-identical to rows mode, also with GPU hits.
- `cpu-sink.cpp` `kimi_cpu_sink_stream_hybrid` with `decode_batch` (prefill behaviour unchanged otherwise):
  - entry as decode: `lookahead_quiesce`, `return_borrowed(-1)`, `prefetch_drain(layer, union)` (an in-flight
    prefetch of a member becomes a hit the consumer waits for, 120 s deadline); no `vram.begin`/`cache.begin(0,0,false)`,
    no `refresh_floor`, no `lookahead_*`, no seeds, no `prepare_prefill_read`, no transients (`streaming_ssd` false),
    no calibration, `[kimi_cpu_prefill_sources]` only with the trace channel;
  - tiers (a hook of `prepare`): row 0 through the tier's decode prepare (heat, hits, admissions, as rows mode's first
    row), then the lane's prepare of the union, then the RAM cache's decode `prepare` of the CPU members (lookups,
    admission; `expert_request::batch_rows` = the member's rows, counted as that many selections, so heat equals rows
    mode's before `aeb_commit`'s correction), `pin_ram_batch`;
  - an admitted miss is read into its RAM-cache slot; after the consumer computes it, `vram.admit` (row 0's reserved
    admissions) and `cache.admit`; the next layer's `prefetch_schedule` runs once this layer's reads are published;
  - GPU routes go to the lane one row each (pseudo-token = route: its token row, member, weight; `nslots = 1`), into
    `gpu_rows` prefilled with -0 (so each row is exactly its weighted product); then the decode finish of the layer;
  - error path also cancels the tier's decode layer (`vram.cancel`) and drains the prefetch.
- Test (`test-ae-verify-batch`, links `build-ae-rust/libverify_batch.a` when present and uses `aeb_plan`): the 3-row
  batch as one grouped run per layer: rows bit-identical to single-token runs; cold layer 1 `ssd_experts = |union|`,
  `ssd_bytes = |union| x expert bytes`; reads admitted (`cache_admitted = ssd_experts`); a repeated verify reads nothing
  and stays bit-identical; a following one-token decode of row 0 hits K of K.

### GPU validation of union mode (not run here)

Same flags as rows mode plus `AE_VERIFY_MODE=union`. Expected:
- load: `[ae_verify_batch] max_tokens=4 mode=union` (stderr);
- first verify layer: `[ae_verify_batch] layer=0 rows=3 slots=10 mode=union union=~21.7 ...`; `mean_ssd_experts` well
  below rows mode's per-verify misses; `gpu_routes > 0` once the tier holds experts;
- `[ssd_sycl_tier] event=first_batch_launch ...` early in decode; periodic `event=report` with `batch_layers` growing,
  `tokens` growing and `dev0_hits > 0` (row 0's decode prepare still admits, so the tier fills under MTP);
- never `[kimi_cpu_sink] n_tokens=K in decode runs ggml's MUL_MAT_ID` for 2..max rows; no `CPU sink layer=... failed`,
  no `decode-batch prepare outside the decode prepare of its layer`, no `prefetch read of a used expert`;
- pass: greedy output identical to rows mode and `AE_VERIFY_MAX=1` (bit-identical per row by construction, GPU routes
  included), `SSD_SYCL_TIER_VERIFY=1` shows no large `path=batch` errors, decode t/s vs rows mode.

## b50-link ring: non-blocking tier uploads (`GGML_SYCL_B50LINK_RING=1`)

The tier's uploads into its slots (refill admissions on GPU0, pinned promotions on GPU1, synchronous `admit` and the
deferred upload thread alike) can go through b50-link's step 2e ring (`rust/b50-link`, `include/b50link.h`, commit
c5967da; Rust, owned by b50-link). The default path is unchanged: `staging_ring::upload`, which host-waits a reused
staging slot's copy and then `ring.wait()` before the slot is published.
- Enable: `GGML_SYCL_B50LINK_RING=1` (exactly `1`). The library is `dlopen`ed `RTLD_NOW|RTLD_LOCAL` from `B50LINK_LIB`,
  else `/app/libb50link.so` (shipped in the `-ring` image), else `libb50link.so` from `LD_LIBRARY_PATH`. Only the
  `b50l_ring_*` symbols are used; the library's LD_PRELOAD interposers do not enter the global scope this way.
  Optional: `GGML_SYCL_B50LINK_RING_SLOTS=<n>` (at least 16 x chunks per expert, at most 4096),
  `GGML_SYCL_B50LINK_COPY_ORDINAL=<k>` (default: the device's first copy-only queue group, else 0).
- Fallback: when the env is unset, the library or a symbol is missing, the build has no Level Zero API
  (`GGML_SYCL_SUPPORT_LEVEL_ZERO_API`), the queue is not Level Zero, or `b50l_ring_new` returns NULL, that device keeps
  the staging rings. Today's path is then unchanged. The fallback is per device.
- Per upload: each role is cut into chunks of at most `slot_bytes` (the staging chunk = the largest padded role,
  capped at 8 MiB), and each chunk goes to `b50l_ring_upload(ring, dst, src, n, &ev)`. The ring copies the source into
  its pinned slot before it returns, so RAM-cache and read-ring sources may be released as before. The slot is then
  published at once (sync `admit`), or the deferred job counts as completed (collect publishes it). The tier keeps
  each slot's `(ticket, ze_event)` list. No host wait.
- Consumers: before a decode call (`launch_activation`) or a batch pass (`launch_batch_pass`) on device d, the
  pending DMAs of its slots are wrapped with `sycl::make_event<ext_oneapi_level_zero>({ev, ownership::keep},
  cq.get_context())` and joined by one `ext_oneapi_submit_barrier(deps)` on d's in-order compute queue, ahead of the
  engine's kernels. A migration's stage-1 copy of a dev0 slot takes them as `memcpy` dependencies on dev0's queue.
  A ticket that `b50l_ring_poll` reports done (or recycled, which the ring only does after the DMA completed) is
  dropped and never wrapped.
- Same-device rule: one ring per device, built on that device's tier queue context (`get_native` of `D.cq`). An event
  of device N's ring only gates device N's queues; no event is ever a cross-device dependency (the
  cmdlist_hw.inl:3310 abort).
- Invariants:
  - `n_slots = (16 + deferred depth 32) x chunks per expert` (3 for roles of 8 MiB or less, so 144). That is at least
    every upload that can be queued before its consumer runs. Pinned host memory = `n_slots x slot_bytes` per device,
    counted against `host.budget_mib` (`pinned_add`).
  - Before a slot is uploaded again, an earlier ring DMA into it that is still pending is waited out (`ring_settle`,
    300 s deadline). The ring's immediate command list is not created in-order, so two DMAs to one destination must
    not overlap.
  - `begin(prefill)` and `release` drain every ring ticket with `b50l_ring_wait` (300 s deadline each) before
    phase work or freeing the arena. A timeout throws (`SYCL tier wait timed out: b50-link ring DMA`).
  - A failed `b50l_ring_upload` (<= 0: oversize, stuck DMA, ...) throws `b50-link ring upload failed rc=N`, which fails
    the layer like any tier error.
- Log lines (stderr):
  - At the first decode layer, one of:
    - `[ssd_sycl_tier] event=b50link_ring enabled=0 reason=env_unset` (or `dlopen_failed:...`, `missing_symbols`,
      `no_level_zero_api_in_build`);
    - per device: `[ssd_sycl_tier] event=b50link_ring enabled=0 device=N reason=not_level_zero|ring_new_failed|native_handles_unavailable`;
    - per device: `[ssd_sycl_tier] event=b50link_ring enabled=1 device=N role=refill|pinned reason=loaded
      lib=/app/libb50link.so slots=144 slot_kib=... pinned_mib=... chunks_per_expert=3 copy_ordinal=1`.
  - After each `event=report` line (periodic, destroy): `[ssd_sycl_tier] event=b50link_ring_report reason=...
    dev0_ring=1 dev0_ring_uploads=... dev0_reuse_wait_spins=... dev0_dep_barriers=... dev0_dep_events=... dev1_...`.
    `dep_barriers` counts the launches that had to wait device-side on a pending upload; `reuse_wait_spins` counts
    the ring's own host spins on slot reuse (should stay near 0; growth means the ring is too small).
  - With the ring, `dev0_refill_gbps`/`dev1_upload_gbps` in `event=report` measure the host enqueue (memcpy into
    pinned plus append), not the DMA.
- Not wired: `b50l_ring_upload_fd`. The tier never reads the drive itself: `admit` and `admit_deferred` receive
  memory pointers from the CPU sink (RAM-cache slots or read-ring buffers) through the `kimi_vram_*` ABI. An SSD-direct
  upload would need an fd+offset in that ABI and the sink's reader, out of scope here.
- GPU validation (not run here): same flags as union mode plus `GGML_SYCL_B50LINK_RING=1`. Pass criteria:
  - greedy output identical to the run without the env;
  - `SSD_SYCL_TIER_VERIFY=1` clean;
  - `dep_barriers > 0` early in decode;
  - no `async SYCL error`;
  - decode t/s compared with the run without the env.

## Known gaps

- Rows mode: the prefetch's per-rank use statistics (`prefetch_check`) see each row's run of a layer, so they count
  up to n times per verify (union mode: once).
- Tier heat counts row 0's selections only (its decode prepare), as rows mode; the RAM cache counts every row's
  (`batch_rows`) and `aeb_commit` subtracts the rejected rows. Rejected rows' experts can still be admitted to the RAM
  cache by a union read (they were read anyway).
- The miss-ratio statistics (`mrc.observe`) and the decode cost lines (`report_miss_cost`, `observe_decode_layer`)
  learn from one-token decode layers only; union layers do not feed them.
- A verify graph has `batched = true` in `graph_compute`, so it runs on `n_threads_batch` rather than the sink's
  `decode_threads` choice. The grouped path computes on the call's participants (`begin_participants(false)`).
- The lane serves VRAM-resident experts only: a member the tier does not hold is computed on the CPU (no transient
  upload, as specified).
- `AE_MTP_EXPERTS=vram` follows the nextn layer's device assignment (`-ngl`). It does not force a device; use the
  override form for that.
