# SYCL VRAM expert tier (autoengine stage A)

Status: compiles and links (`inferssd-server`, icpx, bmg_g21, `-DLLAMA_SSD_STORE=ON`). NOT run on a GPU, no model loaded.
Plan and CUDA->SYCL analysis: `research/inferssd-vram-port.md`. Upstream: wici-ai/inferssd @ 03b8d20a (Apache-2.0).

## What was ported
A decode-only VRAM expert tier on ONE SYCL device. ggml-sycl now answers `ggml_backend_ssd_provider_v1`, so the CPU sink
attaches a provider where it used to find none. The sink is unchanged: the same `ssd::gpu::provider_v1` table, the
same sub-tables (tier v2, residency v3, format v2, deferred v3, policy v5, prefill v10, settings v2).

Kept from the CUDA tier (copied or re-expressed): the slot table (`vram-slot-table.h`, verbatim: heat, victim choice,
leases, seeds, deferred reservations), the layer/format declaration and role padding (4 KiB), the
prepare / launch / admit / finish sequence, deferred uploads with an upload thread and `collect`, the admission cost
model (`update_admission`, `set_miss_cost`, `set_ram_holds`), the activation kernels, and the "weight multiply rounds on
its own" rule in `finish`.

## Files (lines)
New, under `engine/ggml/src/ggml-sycl/ssd/`:

| file | lines | role |
|---|---|---|
| `provider.cpp` | 65 | provider table, `device_ordinal`, `attach_services`, `stream` (mirrors `ggml-cuda/ssd/provider.cpp`) |
| `sycl-tier.cpp` | 823 | tier: formats, arena, slot table use, begin/prepare/launch/admit/finish, deferred upload thread, staging ring, C ABI tables, settings factory (mirrors `vram-tier.cpp`) |
| `decode-engine.h` / `.cpp` | 49 / 190 | decode adapter on `ggml_sycl_mul_mat_vec_q_id` + Q8_1 quantizer + activation kernel (mirrors `generic-compute-adapter.cu`) |
| `vram-slot-table.h` | 433 | copy of the CUDA slot table (2 header lines added) |

Edited elsewhere (minimal): `ggml-sycl.cpp` (+12: `get_proc_address` returns the provider, guarded by
`GGML_SYCL_SSD_TIER`), `ggml-sycl/CMakeLists.txt` (+20: option `GGML_SYCL_SSD_TIER`, default = `LLAMA_SSD_STORE`, adds the
sources, links `ggml-ssd`), `.gitignore` (+1: `engine/inferssd/build-ae/`). No CUDA file touched.
Total new code: 1560 lines (1127 excluding the copied slot table).

## CUDA call -> SYCL
| CUDA | SYCL |
|---|---|
| `cudaSetDevice` (40+ sites) | dropped; device index is a `tier` member (`services->gpu_device`), queues are made on `dpct::get_device(i)` in the ggml-sycl context |
| `cudaMalloc` / `cudaFree` (arena, scratch) | `sycl::malloc_device` / `sycl::free`; arena = blocks of <= min(`max_mem_alloc_size`, 4 GiB); the engine launches once per block touched |
| `cudaMallocHost` | `sycl::malloc_host` |
| `cudaHostRegister` / `cudaPointerGetAttributes` | none in SYCL: pinned staging ring (4 x one role, <= 8 MiB each, per upload path). Payload memcpy -> pinned slot -> `queue.memcpy` -> device; slot reused after its event |
| `cudaStream_t` (compute, upload, deferred) | three in-order `sycl::queue`s with profiling (compute, sync upload, deferred upload) |
| `cudaEvent*` timing / `cudaEventQuery` poll | `sycl::event` from `queue.memcpy`; start = input H2D, end = rows D2H; `get_profiling_info` command_start/end; `event.wait()` |
| `cudaMemcpyAsync` | `queue.memcpy` |
| `cudaStreamSynchronize` | `event.wait()` / `queue.wait()` |
| `cudaMemGetInfo` / reserve registry / OOM reclaimer | `ggml_backend_sycl_get_device_memory`; fixed margin `vram.reserve_mib + 256 MiB`; no reclaimer |
| `ggml_cuda_moe_stream_mmvq_q8_dev` (per expert) | `ggml_sycl_mul_mat_vec_q_id` (mmvq.cpp), one launch per block run for up, gate and down; `ids` = slot index in block |
| `ggml_cuda_moe_stream_mmvq_quantize_dev` | `quantize_row_q8_1_sycl<quantize_q8_1>` |
| `generic_activate` kernel | SYCL `parallel_for` (SwiGLU, SwiGLU+clamp, SiTU) |
| `cuda_check` | exceptions (`std::runtime_error`, `sycl::exception` via queue async handler and `throw_asynchronous` in `finish`) |

Differences from the plan: up and gate are two launches, not one `2*hidden` product, because the pack pads each role to
4 KiB so gate does not directly follow up in rows. Three MMVQ launches per layer per arena block.

## Behaviour
- Decode: `format->prepare` runs the slot table (hits pinned, victims reserved); `launch` queues the whole layer on the
  compute queue and returns; the sink computes misses on the CPU; `finish` waits once, writes only hit rows
  (`row * routing weight`, rounded separately), unpins.
- Admission: ring sources go through `admit` (synchronous, publishes at once); RAM-cache sources through `deferred->admit`
  (upload thread, published by `collect`).
- Formats: up/gate and down types in {Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, MXFP4, NVFP4}. Any layer
  with another type (IQ*, F16, BF16, Q1_0, ...) gets `slots = -1` from `prepare` and stays on the CPU sink; logged once as
  `event=unsupported_format`. This is graceful, unlike the CUDA tier which throws at engine creation. If no layer is
  supported the tier disables itself (`event=disabled reason=no_supported_format`).
- Prefill: `prefill->prepare` returns all `-1`, `lane()` reports engine NONE, `transient_available` 0, seeds are no-ops.
  The sink then runs every prefill expert on the CPU (cpu-sink-vram.inc). `launch/finish/admit_cold` fail loudly if ever
  reached.
- Absent (all optional in the sink): elastic, host jobs, testing, transport.

## Known gaps
1. Prefill (grouped engine, transients, seeds): stage B. Decode-heat therefore builds only from decode misses, no
   prefill seeding; a long prompt warms the tier only through the decode phase.
2. One device only. `services->gpu_device` selects it; no pinned set, no second device (stage C).
3. Formats not in the list above run on the CPU (IQ*, F16/BF16, Q1_0).
4. Slot memory is standard (non-reordered) block layout, so the `_id` kernel is slower than ggml-sycl's reordered tensor
   path for Q4_0/Q4_K/Q6_K. Measure first; a reorder-on-upload is the follow-up.
5. No elastic growth/shrink, no OOM reclaimer: the arena is sized once at the first decode layer
   (`min(budget, free - (reserve_mib + 256 MiB))`) and fixed. Memory the dense graph takes later is not given back.
6. Pinned staging is not admitted against the sink's host-memory ledger (about 8 x one role, tens of MiB at most).
7. The sink waits for ring-source `admit` copies (synchronous) and uses a per-layer `event.wait()` (no polling).
8. Numerics follow ggml-sycl MMVQ, not CPU bit for bit. Not yet compared to the CPU sink.
9. `vram.budget` defaults to `auto`, so with this provider a SYCL context with an SSD store now creates a tier by default.
   `--ssd-vram-budget 0` keeps everything on the CPU.
10. Untested at run time: never executed. The `_id` kernel's `dst_row_stride` / `src1_row_stride` semantics were read from
    mmvq.cpp, not verified on hardware (plan section 3.3 asks for a unit test).

## First GPU run: test plan
Run one device (e.g. `ONEAPI_DEVICE_SELECTOR=level_zero:0`), a MoE model whose experts are Q4_K/Q6_K/Q8_0/MXFP4 (qwen35moe
style), `--ssd-vram-budget 4294967296` (4 GiB; also try `auto`) with the existing SSD store settings. Optionally
`vram.reserve_mib` (as the settings registry spells it) = 1024 and a profile debug channel for per-call timing.
Stop at the first sign of trouble; do not load a model without approval.

Log lines that prove the tier works (stderr):
1. `[ssd_sycl_tier] event=create device=0 budget=fixed ... stage=A decode_only=1` : provider found, tier created.
2. `[ssd_sycl_engine] format=q4_K/q6_K ... kernel=mmvq_q8_1_id` : engine built for a format.
3. `[ssd_sycl_tier] event=allocated device=0 slots=N stride=S blocks=B arena_mib=...` : arena in VRAM. Cross-check with
   `xpu-smi`/`sycl-ls` memory use.
4. `[ssd_sycl_tier] event=first_gpu_launch layer=L experts=K ...` : experts ran on the GPU. Per call with the profile
   channel: `event=decode_call ... device_us=...`.
5. `[ssd_sycl_admission] ... hit_us=... upload_us=...` after the first tokens; hit_us should be below the CPU `ram_us`/`drive_us`.
6. `[ssd_sycl_tier] event=report reason=periodic|destroy ... gpu_hits=... cpu_requests=... launches=... uploads=...`:
   `gpu_hits` grows over tokens and `uploads` flattens as the hot set settles.
7. The sink's own `ssd_gpu_*` counters (cpu-sink.cpp around 4127) should be non-zero.
Failure signals: `event=disabled reason=...`, `event=unsupported_format`, `async SYCL error`, `GPU tier:` errors from the sink.

Checks: (a) same prompt, greedy, with `--ssd-vram-budget 0` vs the tier: outputs equal or within MMVQ noise; (b) tokens/s with
hit rate; (c) a Q4_K-only model first, then a mixed one; (d) a prompt with prefill > 1 token: confirm prefill still runs on
the CPU and decode then hits the tier (hits only come from decode misses admitted at that point).

## Stage C: dual-GPU split (pinned hot tier on the second device)
Status: compiles and links; not run on a GPU. Stage A behaviour is the one-device case: with `vram.budget_pinned` = 0, or
no second SYCL device, nothing below is active.

### Design
- The provider owns both devices. The attached backend's device (`services->gpu_device`, dev0 = renderD128, PCIe5 x8) is the
  REFILL cache: stage A's arena, all decode admissions and refills. The first other ggml-sycl device (dev1 = renderD129,
  PCIe4 x4) is the PINNED hot tier. Each device has its own in-order profiling queues (compute, sync upload, deferred
  upload), arena blocks, staging rings and one decode engine per format (`device_state` in `sycl-tier.cpp`).
- Slots are one global id space in one `vram_slot_table`: `[0, dev0 slots)` refill, the rest pinned. The table gained
  `pinned_from` (`vram-slot-table.h`): victim choice and unrequested reservations never touch slots at or above it;
  `reserve_pinned` / `publish_pinned` (or `publish_upload` for a deferred copy) / `cancel_upload` fill and release them.
  `prepare()` got a `no_admit_mask`. `find()` serves hits from both regions, so lookups, leases and `held()` need no change.
- Pinned admission (promotion). Before each layer's `prepare`, a missed expert is a promotion candidate when: the warm-up is
  over (`warmup_tokens`, 32 decode tokens), its decayed selection count (the table's existing per-layer heat) is at least
  `pin_min_count` (3.0), it is among its layer's top `quota` experts by that count (`quota = pinned slots / layers`, at least
  1), and the layer's quota and the pinned region have room. Candidates are excluded from dev0 admission (so no dev0 victim
  is evicted for them) and get a pinned slot reserved. When the sink offers the payload (`admit` or `deferred->admit`), it is
  copied once to dev1 (sync ring, or the upload thread's dev1 ring) and published. A reservation the sink never fills is
  cancelled at `finish`. Once pinned, a slot is never evicted or refilled, so dev1 uploads happen only during warm-up and
  promotion and stop when the quota fills (the `dev1_upload_bytes_delta` goes to 0).
- Compute: `launch` splits the layer's hits by device (sorted by slot, so dev0 first), queues both engine calls before
  waiting on either (each stages the latent input row to its own device), and `finish` waits on both end events once. Each
  hit row is served by exactly one device, so the two partial results go to disjoint output rows (written, not added; the
  sink sums rows in its ordered reduction). Misses stay on the CPU sink as before.
- Settings: new `vram.budget_pinned` in `registry.def` (bytes or `auto`, default `auto` = dev1 free memory less
  `vram.reserve_mib` + 256 MiB; `0` disables). CLI: `--ssd-vram-budget-pinned VALUE`. dev0 keeps `--ssd-vram-budget`.
  If dev1's queues, engines or arena fail, the tier logs `event=pinned_disabled` or `pinned_allocation_failed` and runs on
  dev0 alone.

### Files changed in stage C
`sycl-tier.cpp` (now ~1000 lines: per-device state, promotion, split compute, per-device telemetry), `vram-slot-table.h`
(+pinned region), `ggml-ssd/settings/registry.def` (+1 line). Provider and decode engine unchanged.

### Gaps
- Promotion needs the payload the sink offers on a miss; an expert is promoted only on a miss after warm-up, not preloaded
  from a ranking file. A `vram.pinned` ranking input would need a sink hook.
- No demotion or re-ranking of pinned experts; a model whose hot set shifts keeps the first set. Quota is per layer.
- The sync promotion copy blocks the sink thread once per expert (RAM-cache sources use the upload thread).
- dev1 compute is waited at `finish` (one host wait per layer), not event-chained across devices.
- Prefill stays on the CPU (stage B); no peer-to-peer. dev0 and dev1 must be distinct ggml-sycl devices.
- Promotion constants (`warmup_tokens`, `pin_min_count`) are compiled defaults, not settings.

### Test plan (first dual-GPU run, once approved)
Flags: `--ssd-vram-budget 4294967296 --ssd-vram-budget-pinned 8589934592` (or `auto`), optionally `--ssd-vram-reserve-mib 1024`
and the profile debug channel; dense layers on dev0. Log lines:
1. `event=create ... stage=C pinned_device=1 pinned_budget=fixed`: second device chosen.
2. `[ssd_sycl_engine] ...` printed twice per format (one engine per device).
3. `event=allocated ... dev0_role=refill dev0_slots=N ... dev1_role=pinned dev1_slots=M`: both arenas exist (M > 0).
4. `event=first_gpu_launch device=1 role=pinned`: experts ran on dev1. Per call with profile: `event=decode_call device=1 role=pinned`.
5. `event=report`: `dev1_hits` grows, `dev1_pinned_used` climbs to `dev1_slots` after warm-up, `dev1_upload_bytes_delta` falls to 0
   (steady state), `promotions` stops growing; `dev0_refill_bytes` / `dev0_refill_gbps` show refill traffic and link rate;
   `cpu_misses` is the CPU's share. Expect dev1 GB/s well below dev0 (PCIe4 x4).
6. Failure signals: `pinned_disabled`, `pinned_allocation_failed`, `promotions_cancelled` growing (sink not offering payloads).
Checks: output equal to the one-device run (greedy), `dev1_upload_bytes_delta` = 0 after warm-up, tokens/s vs stage A.

### Stage C live result and fix (003, Qwen3.6-35B-A3B Q4_K_XL, 2x B50)
Observed: dev1 arena allocated (3731 slots) but `promotions=0`, `dev1_hits=0` after 1665 tokens.
Root cause: promotion was only considered for MISSES. The slot table keeps the hottest experts in dev0 (victims are the
lowest scores), so hot experts are dev0 HITS and never miss; the misses are cold experts whose decayed count (half-life 16
tokens; an expert chosen 1 token in 8 sits near 3) rarely met the 3.0 threshold. Nothing the sink offered could qualify.
(Also `promotions` was never incremented.) The `dev1_slots=0` in the destroy report is benign: release freed storage first.
Fix: (1) hot dev0 hits migrate to dev1 (at most two per layer call): at `finish`, while the hit's dev0 slot is still leased,
the bytes go dev0 -> pinned host staging -> dev1 (separate SYCL contexts), are published as pinned, and the dev0 slot is
released for refills (`release_slot`), so lookups then find the pinned copy and dev1 takes the expert; (2) `pin_min_count`
3.0 -> 1.0 (rank within the layer's top quota still applies); (3) misses still promote through the sink's payload offer.
New one-line counters in `event=report`: `pin_candidates_seen rejected_warmup rejected_count rejected_quota rejected_full
offers_received migrations warmup_tokens_done warmup_tokens_needed promotions`. If `pin_candidates_seen` is 0 nothing reached
the check; the `rejected_*` counter that dominates names the rule that blocks.

### Stage C, step 003c: asynchronous migration, decode tokens only
Live 003b: decode +3.9% but prefill -7.5% (synchronous migration copies on the sink thread). Changes:
- Promotion and migration run only on consecutive decode tokens (`begin(decode)` with token = previous + 1 of the same epoch);
  never in a prefill phase, on a first token after prefill, or a non-consecutive batch call (`rejected_phase` counts them).
- Migration is asynchronous: stage 1 dev0 slot -> pinned host buffer on dev0's copy queue (`mq`), started at `finish`;
  stage 2 buffer -> dev1 slot on dev1's copy queue, submitted by the next prepare's poll once stage 1 completed; the pinned slot
  is published and the dev0 slot released when stage 2 completed. The two SYCL contexts cannot share an event dependency, so
  the chain is advanced by polling event status, never by a host wait (only release/destroy waits: `migrate_wait_us`). The dev0
  slot is marked uploading meanwhile (`pin_source`): still a hit, never a victim.
- At most 4 migrations in flight, 2 started per call. Report adds `migrations_inflight`, `migrations_inflight_max`,
  `migrate_wait_us`, `rejected_phase`.

### IQ expert formats in the decode engine
Added up/gate/down types: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS (all nine have MMVQ kernels in
`ggml-sycl/mmvq.cpp`, `mul_mat_vec_iq*_q8_1_sycl`). ggml-sycl has no MoE `_id` kernel for them, so a new exported shim,
`ggml_sycl_mul_mat_vec_q_one_iq` (mmvq.cpp/.hpp, one expert, standard layout, ncols % 256 or % 32 for IQ4_NL), calls the same
kernels, and the decode engine launches it per resident expert and role (up, gate, down: 3 launches per hit instead of 3 per
block run). Q-types keep the fused `_id` kernel; a layer may mix (e.g. IQ3_XXS up/gate with Q5_K down). Still on the CPU
(slot -1): F16, BF16, Q1_0 and any other type. Each format logs once: `event=format_path format=A/B path=gpu|cpu_sink
up_gate_kernel=mmvq_q8_1_id|mmvq_iq_per_expert down_kernel=...`.
SwiGLU clamp (DeepSeek-V4.1, `expert_activation::swiglu_clamp`): the engine's activation is the CPU sink's expression
(`min(gate, limit)`, `clamp(up, -limit, limit)`, `g / (1 + exp(-g)) * u`) with the per-call limit the sink passes (the layer's
`swiglu_clamp_exp`), and rejects NaN or limit <= 1e-6 as the CPU does. IQ per-expert launches are slower than the fused path;
measure before relying on them (expect a lower hit_us gain on IQ layers). Not run on a GPU.

## deepseek4 (DeepSeek-V4-Flash-0731)
Target: `general.architecture = "deepseek4"`, 43 layers, 256 experts top-6, compress ratios 0,0,4,128,4,128,..., three
hash-routed first layers (`blk.0..2.ffn_gate_tid2eid`), swiglu clamp 10.0, tokenizer pre `joyai-llm` (already known).
Header checked read-only from the four GGUF shards (names, shapes, KV; no tensor data read). Experts: IQ3_XXS / IQ2_XS /
IQ3_S / MXFP4 (ids 18 / 17 / 21 / 39).

Approach: PORT, built on the fork's existing V4.1 plumbing (not a rename of deepseek41). V4 and V4.1 differ in the graph
(hyper-connection lag, head, per-layer overlapping compressors with an indexer compressor, ratios 4 and 128, hash routing)
and in the hparams/tensor set, so mapping deepseek4 onto the deepseek41 path would not be the same graph. The fork already
has the V4/V4.1 dsv4 KV cache (CSA/HCA/lid caches, overlap flag, ratio 4/128: `llama-kv-cache-dsv4.*`, `is_v41` branch)
and the V4.1 builder helpers (hyper-connection pre/mixes/post, top-k mask, raw attention, attention tail, tiled indexer mask).
Source: `~/noevia-work/llama-upstream/wt-combo` HEAD 59945a57a, `src/models/deepseek4.cpp` (graph, hparams, tensors) plus its
llama-arch / llama-graph hooks; read only.

What was added (fork `engine/inferssd/engine/src`):
- `models/deepseek4.cpp` (new): `llm_build_deepseek4`, derived from `llm_build_deepseek41` (which gained a protected no-build
  ctor and `build_graph()`): non-lagged hyper-connection per sublayer, `build_hc_head` (output_hc_fn/base/scale), overlap
  compressed-KV pooling (ratio 4) for the CSA and indexer compressors, HCA pooling via the existing V4.1 function (ratio 128),
  per-layer compressor state restore / pool / snapshot / persist, V4's second query RMS norm, CSA attention through the V4.1
  `build_indexer_mask` (same score, tiling and top-k mask as upstream's unfused lightning indexer), HCA attention over all
  compressed rows, hash routing (`tid2eid` rows of the token ids as `selected_experts`).
- `llama-arch.*`: `LLM_ARCH_DEEPSEEK4` (= 132; 69 is taken by DEEPSEEK2OCR in this tree), name `deepseek4`, tensors
  `blk.N.indexer_compressor_{kv,gate,ape,norm}`, the output head renamed to the file's `output_hc_{fn,base,scale}`.
- `llama-model.*`: hparams (V4 keys incl. compress ratios 0/4/128 check, hash layer count, sqrtsoftplus), tensors (as upstream,
  `wo_a` kept 2D like V4.1), KV cache = the dsv4 cache, graph dispatch, `n_swa` 0, rope type, layer fields.
- `llama-graph.*`: `build_moe_ffn(..., selected_experts_in)` (hash layers hand in their experts; default null = unchanged);
  the fused swiglu clamp for routed and shared experts also for DEEPSEEK4.
- `llama-context.cpp`, `llama-kv-cache.cpp` (indexer Hadamard rotation), `llama-model-saver.cpp`: DEEPSEEK4 beside DEEPSEEK41.
- SSD sink: `src/ssd/model-adapter.cpp` `describe_experts`: DEEPSEEK4 = `matching_up_gate`, `swiglu_clamp` with the per-layer
  `swiglu_clamp_exp` (10.0 in this file), finite clamp required, single token or prefill. The CPU sink and the SYCL tier
  both take the activation and clamp from there. No change was needed in `inferssd/state-dsv4.cpp` (it is not arch specific).
- Not ported: MTP layers (the file has none), the fused LID/top-k-mask ggml ops of the combo tree (the unfused paths are used,
  as V4.1 does), embeddings-layer-input extraction, per-sequence recurrent rollback (the fork's dsv4 cache refuses it).

Expert formats on the SYCL tier: IQ3_XXS, IQ2_XS, IQ3_S and MXFP4 all have decode kernels (IQ ones per expert, MXFP4 fused).
A layer whose up/gate and down types differ (e.g. IQ3_XXS up/gate with MXFP4 down) is supported; the sink requires up and gate
to match.

How to verify on the GPU (not run; compile-checked only):
1. Load: log `arch = deepseek4`; no "unknown model architecture"; tensor count 1328 loaded, no missing-tensor error (the
   names above), `hash_layer_count = 3`.
2. SSD settings: the usual `--ssd-settings`/alias TSV generated by our tooling for the four shards (expert source = JSON array
   of every shard), `--ssd-vram-budget <bytes>`, optionally `--ssd-vram-budget-pinned <bytes>` for the second GPU.
3. Sink: no `layer N: ... not supported` refusal from `describe_refusal`; hash layers 0..2 route through the sink like the
   rest (their ids come from `tid2eid`).
4. SYCL tier lines: `[ssd_sycl_tier] event=format_path format=iq3_xxs/... path=gpu ...` per format, then `event=allocated`,
   `event=first_gpu_launch`.
5. Correctness: greedy output of a short prompt against the combo tree's deepseek4 on the same file (same tokenizer), first
   tokens identical; check a prompt longer than 128 tokens (HCA rows) and one longer than 512 tokens (CSA rows through the indexer
   with tiled top-k) and a multi-turn continuation (compressor state snapshot/restore).
Risks: the graph was ported, not run; the unfused indexer is memory heavy at long context (it is tiled); hash layer expert ids
reach the sink as a graph tensor without the `argsort` node (names `ffn_moe_topk`); the CSA mask and the indexer's own mask are
assumed equal (both come from the same plan builder at ratio 4 with overlap).

## Host memory budget (load + first decode, SSD sink on SYCL)
Incident: the DeepSeek-V4 load took MemAvailable from about 52 GB to 13.9 GB with `--ssd-host-headroom-mib 22528` and a 31 GiB
cgroup, and the kernel OOM killed the unguarded run. The logs end in `sched_reserve`, so the load itself finished and the growth
was during context creation and the graph reserve. They cannot name the allocation; this is the inventory read from the code.

| allocation | sized by | freed after load? |
|---|---|---|
| GGUF mappings (`CPU_Mapped` 47.0 + 46.8 + 4.8 GiB; experts deferred, dense ranges dropped) | model file size | file pages: reclaimable page cache, charged to the cgroup, not counted by the budget; the unused ranges are dropped |
| loader staging: 4 x (64 MiB + 2 x alignment) per `load_all_data` call, i.e. per GPU buffer set (SYCL0, SYCL1) | constants in `llama-model-loader.cpp` | yes, freed at the end of each call. It is already a bounded ring of 4 (not one buffer per tensor). The SYCL "host buffer type" is plain `aligned_alloc` (pageable anonymous memory), not driver-pinned despite the log wording |
| context output buffer (`SYCL_Host`, 0.49 MiB) | n_outputs | no; admitted by the arbiter (`host_take`) |
| sink RAM expert cache | arbiter: min(cgroup `memory.max` less reserve less use, MemAvailable less floor); floor = max(512 MiB, `host.headroom_mib`) + file reserve; grows lazily | no; the reclaimer gives slots back under pressure |
| sink read ring and CPU compute buffers of the graph reserve (host COMPUTE chunks, prefill gathers) | n_ubatch, top-k, expert bytes; admitted by `take_room` (external) | no |
| SYCL tier staging rings (2 per device, 4 slots, <= 8 MiB), decode engine buffers (< 1 MiB), migration buffers (<= 4 x slot stride) | largest expert role, constants | no (until context end) |
| ggml SYCL `pool_host` (matrix-info scratch, tiny), reorder host fallback (`GGML_SYCL_HOST_MEM_FALLBACK`, only when a device allocation fails, temporary) | op | pool at context end |
| driver / JIT / runtime memory of the Level Zero stack | the driver | not controllable here |

What was not governed before: only the cache and the sink's own buffers went through the arbiter, which on Linux limited the
process by the cgroup's `memory.max` and the system's MemAvailable less the floor. Pinned/USM allocations of the SYCL backend
and the tier were not counted anywhere, and a pinned page may sit outside both the cgroup and RSS.

Changes:
- `host.budget_mib` is now enabled on Linux (scope all, `--ssd-host-budget-mib`). The ledger (`ggml-ssd/host/ledger.h`) adds it as
  one more limit beside `memory.max`: the process's own host memory is `RssAnon + RssShmem` plus the pinned/USM bytes reported
  through `ggml-ssd/host/pinned-account.h`. It binds the RAM cache's growth and every arbiter admission like a cgroup limit.
- Default when unset: `min(cgroup memory.max, MemAvailable at start) - host.headroom_mib` (read once, so all clients of the
  context see one value). 0 (no budget) when neither is readable or nothing is left after the headroom.
- Pinned/USM allocations are counted: SYCL tier staging rings and migration buffers, the decode engine's host buffers, the ggml
  SYCL host pool. (Counted twice where the driver does show them in RSS: the budget errs on the safe side.)
- Start-up line from the sink (stderr), once:
  `[ssd_host] budget_mib=... (default|host.budget_mib) planned: cache=... MiB (ceiling) pinned=... MiB staging=... MiB (freed after load) reserve=... MiB (cgroup max=... MiB, MemAvailable=... MiB, headroom=... MiB)`.
  cache is the ceiling left after pinned, staging and the reserve; pinned and staging are planned upper bounds (80 MiB and
  4 x 66 MiB per GPU); the cache itself stays automatic up to that ceiling.
- Loader staging was not changed: it is already a bounded, freed ring.
- Tests updated for the setting's new scope (`tests/ssd/test-settings-telemetry.cpp`).

Limits: nothing here was run. If the growth was driver memory that neither RSS nor our counter sees, the budget cannot see it
either; the existing system term (MemAvailable less the floor) is then the only guard. First run: compare the `[ssd_host]`
line with `MemAvailable` during `sched_reserve`; try `--ssd-host-budget-mib 20000` to confirm the cache stops at the ceiling.

## SYCL op coverage for deepseek4 (first decode)
Live abort: `ggml_sycl_op_concat: unsupported type`. The deepseek4 graph concatenates the raw and compressed K cache
(`k_all`, F16) and the raw and compressed attention masks (F16 with flash attention); the fork's SYCL concat handled F32 and I32 only.
Ported from the combo tree (`~/noevia-work/llama-upstream/wt-combo` @ 59945a57a, ggml-sycl, MIT), same op parameters as the
fork's ggml core: `concat.cpp` (F16, BF16, I16/I64/I8, Q4_0..Q8_0, async copies), `fill.cpp/.hpp` (GGML_OP_FILL: the graph
fills sinkhorn eps, top-k mask zeros and -inf masks), `dsv4-hc.cpp/.hpp` (GGML_OP_DSV4_HC_PRE/COMB/POST, the fused
hyper-connection ops `cparams.ssd_hc_fused` selects by default), and the fused `SWIGLU_CLAMP` GLU kernel
(`element_wise.cpp/.hpp`, the shared expert's clamp) with their `supports_op` and dispatch entries in `ggml-sycl.cpp`.
Checked, no change needed: TOP_K, ARGSORT, SET_ROWS, GET_ROWS, SUM_ROWS, SOFT_MAX, ROPE(_BACK) are in both backends. Not ported:
GGML_OP_LIGHTNING_INDEXER and TOP_K_MASK (the graph uses the unfused paths). Compile-checked only.

## correctness checks (deepseek4 output broken: find the wrong op)
Build (done here, compile only): `-DLLAMA_BUILD_TESTS=ON` in `build-ae`, targets `inferssd-server` and `test-backend-ops`
(`build-ae/bin/test-backend-ops`). The fork's `tests/test-backend-ops.cpp` already had cases for every op in the decode path
(CONCAT, FILL, DSV4_HC_PRE/COMB/POST, SWIGLU_CLAMP, MUL_MAT, MUL_MAT_ID). Added: one block of the model's shapes and types for
n_tokens = 1 and 8 (same file, after the `test_dsv4_hc_post` cases):
- DSV4_HC_COMB (20 iterations), DSV4_HC_PRE and DSV4_HC_POST at n_embd 4096, 4 copies;
- CONCAT F16 for the K cache (`{512,1,128,1}`+64 and `{512,1,2304,1}`+512 along dim 2) and the masks (`{128,n,1,1}`+512 along
  dim 0, F16 and F32), each with views of a, b, both (v = 0..3);
- FILL F16 mask-shaped (finite -1e4 here: the graph's -inf would make the NMSE compare undefined), F16 zeros, F32 scalar;
- SWIGLU_CLAMP (fused GLU) F32 contiguous / non-contiguous and F16, 2048 wide, limit 10;
- MUL_MAT_ID and MUL_MAT with IQ3_XXS, IQ2_XS, IQ3_S, MXFP4 weights, `m,k` = 2048x4096 and 4096x2048 (6 of 32 experts, CPU memory),
  and Q8_0 / Q6_K dense shapes (1024x4096, 4096x2048, 8192x4096).
Run in the GPU job (default mode `test` compares SYCL0 against the CPU backend; read the "FAIL" lines and the NMSE):
```
test-backend-ops test -b SYCL0 -o CONCAT
test-backend-ops test -b SYCL0 -o FILL
test-backend-ops test -b SYCL0 -o DSV4_HC_PRE,DSV4_HC_COMB,DSV4_HC_POST
test-backend-ops test -b SYCL0 -o GLU -p "limit=10"
test-backend-ops test -b SYCL0 -o MUL_MAT_ID -p "type_a=(iq3_xxs|iq2_xs|iq3_s|mxfp4)"
test-backend-ops test -b SYCL0 -o MUL_MAT -p "type_a=(iq3_xxs|iq2_xs|iq3_s|mxfp4|q8_0|q6_k).*n=(1|8),"
# and the rest of the decode path the model uses, whole op lists
test-backend-ops test -b SYCL0 -o GET_ROWS,SET_ROWS,ROPE,SOFT_MAX,SUM_ROWS,TOP_K,ARGSORT,RMS_NORM,SCALE,ADD,MUL,SIGMOID,CPY,CONT,FLASH_ATTN_EXT
```
Where an unsupported op/type is reported "not supported" the scheduler runs it on the CPU (correct, slow); only FAIL lines matter.

Tier verify (`SSD_SYCL_TIER_VERIFY=1`): in the server environment, `SSD_SYCL_TIER_VERIFY_LAYERS=<N>` (default 8) bounds it. For the
first N decode layers that have GPU hits, every hit expert's slot is read back, dequantized on the host and run through up, gate,
the activation and down in float (activations rounded through Q8_0, the same 32-wide quantization the SYCL kernels use), and
compared with the device rows before the routing-weight multiply. It logs
`[ssd_sycl_tier] verify layer=.. expert=.. fmt=up/down dev=.. max_abs=.. rel=.. ref_norm=..` (rel = relative L2 error); healthy is
rel about 1e-3 or below. Deviation from the request: the reference is not the sink's own CPU compute (the SYCL backend cannot
link the CPU backend); for the sink comparison run once with `--ssd-vram-budget 0` and diff the generated tokens.
Server flags for the verify run (hits need a warm tier, so use a fixed budget and a prompt that repeats experts; N counts only
layers with hits):
```
SSD_SYCL_TIER_VERIFY=1 SSD_SYCL_TIER_VERIFY_LAYERS=64 inferssd-server ... --ssd-vram-budget 4294967296 --ssd-vram-budget-pinned 0 ...
SSD_SYCL_TIER_VERIFY=1 SSD_SYCL_TIER_VERIFY_LAYERS=64 inferssd-server ... --ssd-vram-budget 4294967296 --ssd-vram-budget-pinned 8589934592 ...
inferssd-server ... --ssd-vram-budget 0   # CPU sink only: the same prompt, greedy, to diff against
```
Reading the result: all `rel` small with broken text means the tier is right and a dense op (test-backend-ops above) is wrong; a large
`rel` for one `fmt` names the kernel (IQ per-expert path vs fused path); compare `dev=0` (refill) and `dev=1` (pinned) rows.
