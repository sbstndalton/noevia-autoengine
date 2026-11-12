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
