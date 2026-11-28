# inferssd VRAM tier -> SYCL (Arc B50) port plan

Source: wici-ai/inferssd @ 03b8d20a, tree `~/noevia-work/autoengine/engine/inferssd/engine`.
All paths below are relative to `ggml/src/` unless they start with `src/`.
Read-only analysis; nothing was built or run.

## 0. Headline findings

1. The tier sits behind a clean seam: a versioned C function-table "provider" (`ssd::gpu::provider_v1`), found via
   `ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_provider_v1")`. A SYCL backend only has to return such a
   table. The CPU sink never links CUDA.
2. There is already a second, generic provider: `ggml-ssd/gpu/graph-lane.cpp` (Metal + Vulkan use it, prefill only, via plain
   ggml graphs). Its template (build a tiny ggml graph of `ggml_mul_mat` over the experts and run it through the backend)
   is the right shape for a SYCL prefill lane. It is gated to iGPU/host-pointer-import devices today (graph-lane.cpp:478),
   which a discrete B50 fails.
3. ggml-sycl already has an exported fused MoE decode kernel, `ggml_sycl_mul_mat_vec_q_id` (mmvq.cpp:1275, mmvq.hpp:29), that takes
   stacked expert weights + a device `ids` array + Q8_1 input. With the tier's slot arena as the "stacked weights" and
   slot indices as `ids`, this is nearly the entire decode compute path. No such CUDA-side trick is needed.
4. The CUDA tier is single-device per context. There is no multi-GPU support (details in section 4).
5. Recommended path: write a new `ggml-sycl/ssd/` provider (new tier, ~1.5-2k lines, not a line-by-line port of the 2591-line
   vram-tier.cpp) that reuses the slot table (`vram-slot-table.h`, backend-agnostic) and the sink-side policy untouched.

## 1. How the CPU sink finds and calls the tier

### 1.1 Registration / lookup (ABI)
- ggml-cuda exports the hook in its reg object: `ggml-cuda/ggml-cuda.cu:6709` (`if strcmp(name,"ggml_backend_ssd_provider_v1")
  return ggml_backend_cuda_ssd_api_v1`), compiled only with `GGML_SSD_CUDA_EXECUTOR` (`ggml-cuda/ssd/CMakeLists.txt:13`).
  Metal: `ggml-metal/ggml-metal.cpp:874`; Vulkan: `ggml-vulkan/ggml-vulkan.cpp:16268` (both return `ssd::gpu::graph_lane_provider`).
  **ggml-sycl: `ggml-sycl/ggml-sycl.cpp:5232` returns nullptr for everything except split_buffer_type** -> no provider -> CPU only.
- Not "kimi_vram_*" symbol lookups by the sink. The sink never dlsyms. The loader is `src/ssd/options.cpp:167-210`
  (`llama_ssd_context::attach_backend`), called per backend from `src/llama-context.cpp:306`. It does
  `reg_get_proc_address` -> `get_provider_v1()` -> checks `version==2`, `size==sizeof(provider_v1)`, non-null
  `device_is_unified/device_ordinal/attach_services/stream` (options.cpp:179), optional `transport` table
  (version 1, options.cpp:182-187), `device_ordinal(backend)` (<0 and no transport => silently no tier, options.cpp:191), stores
  `services.gpu`, `services.gpu_device`, creates the optional dense transport, then `attach_services(backend,&services,...)`.
- The table: `ggml-ssd/gpu/provider.h:12-29`: `{version=2,size, api, residency, format, prefill, elastic, deferred, host, policy,
  settings, testing, transport, device_is_unified(int), device_ordinal(backend), attach_services, stream(backend)}`.
  CUDA fills it at `ggml-cuda/ssd/provider.cpp:21-33` from `extern "C" kimi_vram_*_get_api()` functions
  (the "kimi_vram_*" names: `kimi_vram_tier_get_api`, `_residency_`, `_format_`, `_prefill_`, `_elastic_`, `_deferred_`,
  `_host_`, `_policy_`, defined at `vram-tier.cpp:2552-2573`). The per-API structs are in `ggml-ssd/gpu/vram-tier-api.h`:
  tier 2 (:46), residency 3 (:76), format 2 (:127), prefill 10 (:226), deferred 3 (:262), elastic 5 (:285), host 3 (:352), policy 5 (:384).
  Optional/null-able: `residency, format, elastic, deferred, host, policy, testing, transport`. Required by the sink:
  `api`, `prefill`, `settings`, `stream`, `device_*`, `attach_services` (`ggml-cpu/ssd/cpu-sink.cpp:288-295`).
- The sink copies the table by value into `sink_configuration.gpu` (cpu-sink.cpp:178, 296) and validates each sub-table version
  and every function pointer in `sink_vram::initialize` (`ggml-cpu/ssd/cpu-sink-vram.inc:85-215`, e.g. prefill needs version 10 and
  all 13 fns :142; elastic version 5 :153; residency 3 :162; deferred 3 :169; settings 2 :179; policy 5 :196; host 3 :204).
- Tier instance: `settings_api->create(settings, services, err, n)` (cpu-sink-vram.inc:185; CUDA impl
  `ggml_backend_cuda_ssd_tier_settings_get_api` at vram-tier.cpp:2583; the table is `ggml-ssd/gpu-tier-settings.h:13`). Budget from
  typed `vram.budget` setting (`tier_bytes(has_gpu)`, cpu-sink-vram.inc:96-99).

### 1.2 No tier / prefill-only tier
- No provider (CPU backend or SYCL today): `options.cpp:171-175` returns; sink `has_gpu=false`; `initialize` returns at
  cpu-sink-vram.inc:~121 (`if (!bytes) return;`) or throws "GPU provider was not injected" if a budget is set without GPU.
  Every routed expert runs on the CPU sink (`cpu-sink.cpp:3392..4715`), RAM cache + SSD ring only.
- `residency == nullptr` => `prefill_only=true` (cpu-sink-vram.inc:127): `prepare/launch/admit/finish` become no-ops (:324,359,382,455),
  decode stays on CPU, only grouped prefill is offered. This is the graph-lane mode (graph-lane.cpp:621-626).

### 1.3 Call sequence per MoE layer (sink thread = the ggml-cpu graph thread that runs the sink op)
Request boundary: `kimi_cpu_sink_begin(epoch,token,decode)` -> `vram.begin` (cpu-sink.cpp:4371; `api->begin`, cpu-sink-vram.inc:262);
`phase_complete(decode)` after graph reserve (cpu-sink.cpp:4405, `elastic->phase_complete`); prefill `reserve_accumulate` (:4418);
load time: `vram.reserve` (cpu-sink.cpp:1813 -> `elastic->reserve`), `preload_slots/preload` (:1891-1908).

Decode (one routed layer, `cpu-sink.cpp` entry near :4560-4720):
1. `vram.prepare` (:3392 -> cpu-sink-vram.inc:321): builds <=16 `kimi_vram_request` (layer, expert, weight, 3 role identities =
   file dev/inode/offset/bytes/mtime), calls `deferred collect` first (:338), then `format->prepare(ctx, reqs, n, &format, slots[])`.
   Tier does admission/lookup and pins hits; `slots[i]>=0` = GPU hit, `-1` = CPU work.
2. `vram.launch(input f32 latent row, activation)` (:4608 -> `format->launch`). **Non-blocking**: queues up/gate/act/down for all hits
   on the engine stream; the sink then computes the misses on the CPU and streams SSD concurrently.
3. For each miss expert, after its CPU compute: `vram.admit(i, data[3], borrow)` (:3618,3645,3690,4669-4699). With deferred uploads the tier
   queues an H2D copy on its upload thread (`deferred->admit`, `*queued=1`), source RAM slot stays leased until `collect`.
   Eviction decisions (heat, `candidate_saving`, `ram_holds`, miss costs) are in the tier/`vram-slot-table.h`.
4. Optional "host jobs": `host->launch` (:3609) runs RAM-resident misses on the GPU via page-locked copy (discrete) or in place (ATS);
   priced by `costs2` and `register_host` (see 2.2).
5. `vram.finish(out, stride)` (:4715 -> `api->finish`): waits for the engine's end event, writes **only GPU-hit rows**
   (weighted by routing weight, incl. separate rounding) into `expert_output`, unpins; CPU rows untouched. Sink then reduces in order
   (`READY_FIRST` is mandatory with a tier, cpu-sink-vram.inc:122).
6. Next layer: `collect(wait_layer)` publishes finished uploads.

Prefill (grouped, `cpu-sink.cpp:3796-4163`):
`prefill->seed_routes` (route counts per union expert) -> `prefill->prepare(union, format)` (:3871; returns `slots[]`, `lane()` tells
engine NONE/BATCHED, vector_tokens, in_place, byte costs) -> optional per-expert transients from RAM/SSD ring
(`select_prefill_transient`, cpu-sink-vram.inc:542; `stage()` callback hands ring slots back) -> `prefill->launch(f32 input rows,
route_request_index[tok][slot], weights, transient[])` (:4010-4044; copies all caller buffers before return, then a worker thread runs)
-> CPU computes its share concurrently -> `prefill->finish(output rows, stride, stats)` (:4111) **adds** into rows
(accumulate, CPU may have written) -> `calibrate_prefill` feeds the cost table that decides GPU vs CPU per expert
(`ssd/place/layer-plan.h`). `seed_host/seed_wait` copy hot prefill experts into empty decode slots.

### 1.4 Threading
- Sink thread calls everything synchronously except async work the tier owns: `worker` thread (vram-tier.cpp:1690, prefill + host
  job worker), `upload_thread` (:1691,1531; deferred H2D copies, one `deferred_stream`), engine streams in adapters.
  Tier uses `mutex`/`cv`; `lifecycle_mutex` for policy calls (any thread). Per-thread CUDA device context is set explicitly
  (`cudaSetDevice` before every use: 40+ sites). SYCL has no per-thread device context, so this goes away (a win).
- Sink asks tier to pin its threads off the coordinator's CPUs (`policy->set_thread_cpus`, cpu-sink-vram.inc:224-239). Keep as is.

## 2. CUDA runtime inventory (vram-tier.cpp 2591 L, transport.cpp 431 L, provider.cpp 34 L, adapters) and SYCL equivalents
Counts are approximate; "L" = line of first/representative use.

| Purpose | CUDA use (file:line) | SYCL / USM equivalent |
|---|---|---|
| Device select | `cudaSetDevice` (vram-tier.cpp:261,346,407,565,...; transport.cpp:301-383; every adapter entry) | drop; hold a `sycl::queue` per device (`dpct::get_device(i).default_queue()` is an in-order queue, `dpct/helper.hpp:719-723`); `ggml_sycl_set_device(i)` only if calling ggml-sycl internals |
| Device alloc (slot arena, scratch) | `cudaMalloc`/`cudaFree` via `allocate_dram/free_dram` (vram-tier.cpp:648-666), `ggml_cuda_malloc_reclaiming` (backend-functions.h:25, ggml-cuda.cu:1224), `cudaMemset(Async)` | `sycl::malloc_device(bytes, q)` + `sycl::free`; `q.memset`. Tier arena is a few large blocks + slot stride; USM device alloc max single alloc is limited by `info::device::max_mem_alloc_size` (Arc: ~ 4 GiB or less per alloc unless `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`/relaxed limits) -> allocate many <=4 GiB blocks (the tier already uses "elastic blocks", vram-tier.cpp:624,699) |
| Memory query / reserve | `cudaMemGetInfo` (:313), `ggml_cuda_reserve_*` (reserve-*.h, ggml-cuda.cu:5876), OOM reclaimer (ggml-cuda.cu:1084) | `ggml_backend_sycl_get_device_memory(dev,&free,&total)` (ggml-sycl.cpp:4431; uses `dpct get_memory_info`, needs `ext_intel_free_memory`). No allocator hook: replace reserve/reclaimer with a fixed headroom (settings `vram.reserve_mib`) and a one-shot allocation retry that shrinks the tier |
| Pinned host mem (staging, rows) | `cudaMallocHost`/`cudaHostAlloc`/`cudaFreeHost` (transport.cpp:54,87; adapters), `ggml_cuda_admit_host_alloc` (host budget) | `sycl::malloc_host(bytes, q)` (existing wrapper `ggml_sycl_host_malloc` common.cpp:25-44) |
| **Host registration of mmapped/RAM-cache memory** | `cudaHostRegister/Unregister` (vram-tier.cpp:2448,2465), `cudaPointerGetAttributes` (:1546) | **No SYCL equivalent** (ggml-sycl.cpp:5232 says so). Options: (a) staging ring: pinned `malloc_host` ring (e.g. 8-16 x one-expert-sized slots), memcpy source -> ring slot on the upload thread, `q.memcpy` ring -> device, release slot on event. Costs one extra host memcpy (~10 GB/s per core; hidden behind PCIe 4.0 x8/x16 limits) and CPU time that competes with the sink. (b) USM "shared"/`malloc_host` for the RAM cache itself so cache slots are already DMA-able (`kimi_vram_host_api` `register_host` then returns 0, "no-op where device reads in place"; sink treats `in_place_only` specially). Prefer (b) for the RAM-cache slab if the sink's ring/cache allocation can be swapped to a backend allocator (they use `ssd::platform::aligned_alloc_bytes`, graph-lane.cpp:152); otherwise (a). (c) Level-Zero import of an external host pointer (`zeMemAllocHost` import via `ZE_external_memory_import`/`sycl::ext::oneapi::experimental` is not generally available) - not recommended |
| Streams | `cudaStreamCreateWithFlags(NonBlocking)` (upload, deferred, seed, seed_host, host_copy, engine streams: vram-tier.cpp:118,198,209,222,92; adapters) | one `sycl::queue` per stream, `sycl::queue(ctx, dev, sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()})`. Copy queue and compute queue on one device share the L0 context; Arc has a dedicated copy engine (blitter) used for `queue.memcpy` on a separate queue |
| Events (sync) | `cudaEventCreate(DisableTiming)`, `Record`, `Synchronize`, `cudaStreamWaitEvent` (transport.cpp:63,85,125; group adapter :383-467) | `sycl::event e = q.memcpy(...)`; cross-queue wait: `q2.ext_oneapi_submit_barrier({e})` or `q.submit([&](handler&h){h.depends_on(e); ...})`; host wait `e.wait()`; `ext_oneapi_submit_barrier()` on an in-order queue returns a barrier event for "record" |
| Events (timing) | `cudaEventCreate` pairs + `cudaEventRecord` (vram-tier.cpp:83-98,170,188,207,1258; group adapter :134,392-466; cost lines `*_us`) | profiling queue + `event.get_profiling_info<info::event_profiling::command_start/end>()` (ns). Per-op events allocated per call; keep a small pool |
| Async memcpy H2D/D2H/D2D | `cudaMemcpyAsync` (vram-tier.cpp:573,1314,1335,1343,1475; adapters) and sync `cudaMemcpy` (:686,956) | `q.memcpy(dst,src,n)` (returns event; with in-order queue it is ordered); `.wait()` for the sync cases |
| Device sync | `cudaStreamSynchronize` (:1078,1079,589...), `cudaDeviceSynchronize` (:656) | `q.wait()` (or wait the last event) - note `q.wait()` is a full host stall like CUDA |
| Device query | `cudaDeviceGetAttribute(PageableMemoryAccessUsesHostPageTables)` (:399) -> `host_readable` (ATS) ; `unified` via `ggml_cuda_unified` | B50 is discrete: `host_readable=false`, `unified=false` constants. Keep `device_is_unified()` returning false |
| Peer access | none in the tier (no `cudaDeviceEnablePeerAccess`; multi-device not implemented) | n/a |
| Kernel attrs | `cudaFuncGetAttributes` (group adapter :203) | drop |
| Error handling | `cuda_check` -> `std::runtime_error` | catch `sycl::exception`, `std::runtime_error` |
| Custom kernels | `generic_activate` (generic-compute-adapter.cu:35), `group_activate/group_scatter` (group-compute-adapter.cu:53,66), `vram-activation.cuh` `kimi_vram_activate` | 3 small SYCL `parallel_for`s (elementwise; SwiGLU, SwiGLU+clamp, SiTU; scatter-add with optional per-expert post-norm RMS). ~120 lines |

Non-CUDA parts of vram-tier.cpp that can be kept verbatim: slot table, heat/eviction (`vram-slot-table.h`, 431 L), lease/pin logic, host cost
model, deferred job queue logic, settings parsing, reports. Roughly 55-60% of the file is backend-neutral and can be moved to a shared header
once the CUDA bits are behind a small `device_ops` struct (alloc, memcpy_async, event, wait, stream).

## 3. Compute adapters and the closest ggml-sycl pieces

### 3.1 What the CUDA adapters call
- `vram-compute-api.h`: engine seam `vram_format_compute_api` (v4, decode: create/compute/launch/host_rows, :14-26) and
  `vram_group_compute_api` (v3, prefill: create/reserve/begin_layer/compute/finish_layer, :49-86).
- Decode engine `generic-compute-adapter.cu`: H2D copy of f32 input (:215); `ggml_cuda_moe_stream_mmvq_quantize_dev` (declared
  backend-functions.h:14, defined `ggml-cuda/mmvq.cu:1221`, wraps `quantize_row_q8_1_cuda`); per expert
  `ggml_cuda_moe_stream_mmvq_q8_dev` (mmvq.cu:1238, wraps `mul_mat_vec_q_switch_type`) or `..._mmvf_dev` for F16/BF16 (mmvf.cu:867);
  activation kernel (:231); down rows quantized once then per-expert product (:236); D2H into pinned `host_down` (:237). Up and gate are
  fused as one `2*hidden` product when gate follows up in the slot (:226). Support set: `ggml_cuda_moe_stream_mmvq_supports`
  (mmvq.cu:1285): BF16, F16, Q1_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, MXFP4, NVFP4, Q2_K..Q6_K, IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_S/M, IQ4_NL/XS.
  Geometry limits: latent,hidden <= 16384, max 16 hits (:79).
- Prefill engine `group-compute-adapter.cu` + `group-matmul.cu`: `ggml_cuda_moe_stream_mm_*` wraps ggml-cuda MMQ
  (`ggml_cuda_moe_stream_mmq`, mmq.cu:251), MMVQ (`ggml_cuda_moe_stream_mmvq`, mmvq.cu:1300), or dequant+cuBLAS GEMM
  (group-matmul.cu:100-125, 342-394); per expert chunk: quantize rows gathered by `route_rows` -> up, gate -> activate -> quantize -> down
  -> scatter-add (`group_scatter`) into a device accumulator (group-compute-adapter.cu:412-446). These CUDA internals are `extern "C"`
  private functions in ggml-cuda (normal link, backend-functions.h:1-3), not public API.

### 3.2 ggml-sycl equivalents (`ggml/src/ggml-sycl/`)
| Need | SYCL function | Status |
|---|---|---|
| Fused MoE decode MMVQ over stacked experts | `ggml_sycl_mul_mat_vec_q_id(type, vx_base, vy(Q8_1), ids_dev, dst, ncols, nrows, n_experts_used, expert_weight_stride, dst_row_stride, src1_row_stride, queue)` mmvq.cpp:1275 / mmvq.hpp:29 | **Exported (non-static).** Standard (non-reordered) block layout only. Types: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, MXFP4, NVFP4 (:1285-1355). **No IQ*, F16, BF16, Q1_0** -> those formats need the fallback in 3.3 |
| Q8_1 activation quantizer | `quantize_row_q8_1_sycl<quantize_q8_1>(x, vy, kx, ky, kx_padded, stream)` quantize.hpp:196 (template, header-visible; used in the fused path, ggml-sycl.cpp:3850) | OK (include `quantize.hpp`; padding = `GGML_PAD(ne,MATRIX_ROW_PADDING)`) |
| Single mat-vec | `ggml_sycl_op_mul_mat_vec_q(ctx, src0, src1, dst, ...)` mmvq.cpp:1080 | Exported but ggml-tensor-shaped; do not use directly |
| MMQ (batched) | `ggml_sycl_op_mul_mat_q` mmq.cpp / mmq.hpp:61 | Exported, tensor-shaped; Q4_0..Q6_K only |
| Dequant+GEMM / oneDNN | `ggml_sycl_op_mul_mat_sycl` (ggml-sycl.cpp:2148), dequantize.hpp | static/ggml-tensor-shaped |
| ggml's own MUL_MAT_ID | `ggml_sycl_mul_mat_id` (ggml-sycl.cpp:3864): decode (ne12==1) tries the fused path (`ggml_sycl_mul_mat_id_mmvq_fused` :3820, F32 src1, no reorder, returns false otherwise); else a **per-expert loop with a host `stream->wait()` after copying `ids` to host** (:3880-3890), calling `ggml_sycl_mul_mat` per expert. SYCL graphs are disabled for MUL_MAT_ID for that reason (:4594) |
| Reorder layout | `reorder_qw_*` (ggml-sycl.cpp:3418-3608), `opt_for_reorder` (:3620) rewrites weights in place for Q4_0/Q8_0/Q4_K/Q6_K when `tensor->extra->optimized_feature.reorder` | Applies only to tensors with `extra`. Raw-USM slot memory has no `extra`, so it stays standard layout and the `_id` kernel is correct for it (mmvq.hpp:27 says exactly that). Cost: slower than reordered kernels (ggml-sycl's reorder is a notable Arc speedup, esp. Q4_0/Q4_K/Q6_K); possible later optimization |

### 3.3 Which path is simplest
- **Decode, fast path (recommended):** call `ggml_sycl_mul_mat_vec_q_id` directly. For hit slots `s_i` in the tier arena (slot layout is
  `[up|gate|down]` per slot, vram-tier.cpp:463): `ids_dev = {s_i}` (host-pinned int32, H2D with the input), `vx_base = arena + role_off`,
  `expert_weight_stride = slot_stride`. Up and gate are contiguous: one launch with `nrows = 2*hidden` for the whole hit set (src1 shared,
  `src1_row_stride=0`); then activation kernel; then quantize hidden rows (`quantize_q8_1`, ne11 = hits) and a launch for down with
  `src1_row_stride = padded_bytes`. That's 2 MMVQ launches + 2 quantize + 1 activation per layer regardless of hit count, fewer than CUDA's
  per-expert launches. Verify one detail: the moe kernel's `dst_row_stride` and `nrows` semantics (mmvq.cpp:1235-1272) with a unit test.
- **Everything else (IQ*, F16/BF16, and prefill):** build a tiny ggml graph and run it with the SYCL backend, exactly as graph-lane does
  (graph-lane.cpp:197-231 `learn`: probes `ggml_backend_dev_supports_op` for the format; :268-313 `run_batch` builds `ggml_mul_mat` up/gate,
  fused swiglu or silu*mul, `ggml_mul_mat` down; `ggml_backend_graph_compute`). Expert weights become `ggml_tensor`s whose `data` points at
  arena slots via `ggml_backend_tensor_alloc(buffer, tensor, ptr)` (graph-lane.cpp:257): a `ggml_backend_buffer` over each arena block (create with
  `ggml_backend_buft_alloc_buffer`/own `ggml_backend_buffer_t` wrapping a USM pointer; ggml-sycl.cpp:351 `ggml_backend_sycl_buffer_context`). For
  prefill use one `ggml_mul_mat_id` over a stacked slice if experts are contiguous in the arena, else per-expert `ggml_mul_mat` (what the lane does).
  Cost: a host wait inside `ggml_sycl_mul_mat_id` (:3880) if `MUL_MAT_ID` is used; avoid by using per-expert `ggml_mul_mat` with gathered
  rows as the lane does. Upside: zero touching of SYCL internals, MMQ/dequant/oneDNN chosen by ggml, all formats ggml-sycl supports.
- **Do not** call static kernels from a new TU: `mul_mat_vec_q_*` and `launch_mul_mat_vec_q_moe` are file-static/templated in mmvq.cpp. Only
  `ggml_sycl_mul_mat_vec_q_id` is exported. If more control is needed, add a small exported shim in `ggml-sycl/ssd/` that includes
  `mmvq.cpp`-level headers (same TU group), not a runtime-discovered DSO (CUDA does the same via backend-functions.h).

## 4. Multi-device
- CUDA tier is single-device: `tier::device` (vram-tier.cpp:72,236), set once from `services->gpu_device`; arena, streams, events, engines are all on
  it. `options.cpp:172` throws `"one GPU expert executor per context is supported"` if a second GPU backend with a provider is attached, and
  `ggml_backend_cuda_ssd_attach_services` refuses `gpu_device != context->device` (ggml-cuda.cu:5826). No peer access, no cross-device copies anywhere.
- For 2x B50 (dev0 = faster PCIe link, dev1 = hot set): two ways.
  1. **Provider owns two devices** (recommended). Backend attached = dev0 (the llama dense-layer GPU backend). The SYCL tier opens its own
     queues on both devices; `provider_v1.device_ordinal` still returns 0. Tier splits slots: **dev1 = pinned hot set**
     (preloaded by `elastic->preload` / seeds, never evicted: add a `pinned` flag to `vram-slot-table.h` entries, set by the preload path and
     by prefill seeds with `heat >= threshold`; the slot table's eviction skips pinned) and **dev0 = refill cache** (normal heat eviction +
     deferred uploads; fastest link for churn). `prepare` returns `slots[]` as global ids (device encoded in the high bits).
     Per layer: input row (latent floats, tiny) is sent to both devices (two H2D from the pinned staging), each device runs its hit set on
     its own queue concurrently, results come back via D2H into two host rows, `finish` sums them. Cross-device P2P is unnecessary because
     only latent-sized vectors move (4-16 KB); avoid `dev2dev` through host except for this.
  2. Two providers/contexts: needs changing options.cpp:172 and the sink (`gpu` is a single provider copy, cpu-sink.cpp:178). Rejected: invasive.
- Required changes: `attach_backend` accepting a second SYCL backend as a no-op (or provider self-enumerating via `dpct::dev_mgr`), per-device
  `ggml_sycl_set_device`, a `device` field in slot ids, and memory accounting per device (`ggml_backend_sycl_get_device_memory(dev)`, ggml-sycl.cpp:4431).
  Prefill transients: keep on dev0 only first.

## 5. Staged plan

Supported formats today (explicit format API, `kimi_vram_expert_format`, vram-tier-api.h:112-125): any ggml_type for up/gate (`weight_type`) and
down (`down_type`), per-layer lists allowed (mixed formats), constraints: rows whole blocks, latent/hidden <= 16384, <=16 slots per layer, same
latent/hidden/n_experts in every listed layer. Activations: SiTU(0, Kimi), SwiGLU+clamp(1, DeepSeek/Muse style), SwiGLU(2, qwen35moe-style)
(`kimi_vram_activation`, :107-111). Decode engine type set = 3.1 list (the CUDA mmvq set; `IQ2_XXS/Q2_K` pair explicitly retired, generic-compute-adapter.cu:74).
So qwen35moe (Q4_K/Q5_K/Q6_K/Q8_0/MXFP4 mixes) and deepseek (Q4_K, Q2_K...IQ in unsloth variants) are covered by the fast SYCL path except IQ*.

### Stage 0 (optional, 1-2 days, ~150 L): graph-lane on SYCL, prefill only
Register `ggml_backend_ssd_provider_v1` in `ggml-sycl.cpp:5232` returning `ssd::gpu::graph_lane_provider`; add `../ggml-ssd/gpu/graph-lane.cpp` and
`target_link_libraries(ggml-sycl PRIVATE ggml-ssd)` to `ggml-sycl/CMakeLists.txt` (Vulkan: ggml-vulkan/CMakeLists.txt:55-62 for the pattern). Change
the gate `device_ordinal` (graph-lane.cpp:478) to accept discrete devices, and `reserve_work` (:144-160) to allocate a normal backend buffer
(`ggml_backend_dev_buffer_type` -> alloc) with `ggml_backend_tensor_set` copies in `place_weights` (:252-266) instead of `buffer_from_host_ptr`
(which SYCL does not implement: `props.caps.buffer_from_host_ptr` false). Gives measurable proof that sink<->SYCL integration works.
Risk: every weight is copied per layer over PCIe (no residency) so it only wins when the cost table says so (it is self-calibrating).

### Stage A: minimal decode tier, 1 SYCL device (6-9 days, ~1800 L new)
- New `ggml-sycl/ssd/`: `provider.cpp` (~120 L, mirrors cuda provider.cpp), `sycl-tier.cpp` (~1100 L: arena blocks, slot table reuse,
  residency `held`, `begin/prepare/launch/admit/finish/cancel`, deferred uploads on an upload thread with a staging ring, elastic/preload/reserve
  stubs, policy/host tables as minimal or null; tier `format`/`api`/`prefill` tables must be fully non-null per sink validation, with `prefill->lane()`
  returning `ENGINE_NONE` until Stage B), `decode-engine.cpp` (~350 L: `_id` MMVQ path + activation kernel + Q8_1 quantize + events), SYCL elementwise kernels (~120 L).
- Extract the CUDA-free pieces of vram-tier.cpp (slot table, residency, deferred bookkeeping) to a shared header with `device_ops` (~600 L moved, ~200 changed).
- Provider returns `host=nullptr` (no host jobs; `host_ready()` false, cpu-sink-vram.inc:425), `deferred` present (uploads via staging ring),
  `elastic` minimal, `policy` minimal (miss costs only; `reclaim_host` returns 0). `transport=nullptr` (dense staging not needed; `options.cpp:191` allows).
- Exit criteria: decode hit rows bit-compatible within MMVQ tolerance vs CPU sink on qwen35moe Q4_K/Q6_K; hit-rate and `ssd_gpu_*` counters
  (cpu-sink.cpp:4127) populated.

### Stage B: prefill grouped compute (4-6 days, ~700 L)
Implement `prefill` table: `prepare` (resident vs transient/CPU split), `launch/finish` on a worker thread using the graph approach of 3.3
(per-expert `ggml_mul_mat` graph on a secondary `ggml_backend_t` from `ggml_backend_dev_init`, as graph-lane.cpp:499) with an accumulator and
route scatter-add (small SYCL kernel); transient experts via staging ring -> device scratch slot; stats (`kimi_vram_prefill_stats`,
vram-tier-api.h:154-189) from profiling events; `lane()` reports BATCHED with byte costs so the sink's place table picks GPU. `seed_*` copy hot
prefill experts into empty decode slots (reuse upload path). Risk: ggml-sycl's `MUL_MAT_ID` host wait; use per-expert `MUL_MAT`.

### Stage C: second device pinned set (3-5 days, ~500 L)
Per section 4 option 1: `pinned` flag + per-device arena + per-device queues/events, slot id encodes device, two-way input/output, per-device memory
accounting, `attach_backend` tolerance. Preload policy: pin top-N by heat from a previous run or from a `vram.pinned` setting.
Total: ~3.5k new/changed lines, 14-22 working days for one engineer (+3-5 days integration/benchmarks).

### Risks
- **Reorder layout**: ggml-sycl's fast Arc kernels need `reorder_qw` weights; slot memory is standard layout so the `_id` kernel is
  slower than the tensor path for Q4_0/Q4_K/Q6_K (ggml-sycl.cpp:3820-3830 deliberately bails). Mitigation: a one-time per-slot reorder on upload (kernels at :3418-3590) at cost of a 2nd
  pass; evaluate after Stage A numbers.
- **Type coverage**: `_id` kernel misses IQ*/F16/BF16/Q1_0; those fall to the graph path or CPU.
- **In-order queue sync cost**: one in-order queue per device serializes the dense graph and the tier if they share `default_queue`; use a separate
  queue for tier compute and copy (cross-queue via `ext_oneapi_submit_barrier`/`depends_on`). The sink expects `launch` to be non-blocking and
  `finish` to wait once; keep one `wait()` per layer. Host `q.wait()` in the hot path costs ~tens of us on L0; event-completion polling (`e.get_info<command_execution_status>`) is cheaper.
- **No hostRegister**: RAM-cache -> device copies need a pinned ring or allocator swap (section 2); extra memcpy competes with sink CPU threads
  and with SSD streaming bandwidth. `register_host` semantic ("a copy may not span two registered ranges") disappears.
- **Allocation limits**: Arc USM per-allocation cap (~4 GiB) and lack of allocator OOM hook; B50 has 16 GB. Size tier from
  `get_memory_info` minus dense weights/KV, with explicit headroom (setting `vram.reserve_mib`).
- **oneAPI/L0 version**: needs `sycl_ext_intel_free_memory`/`get_memory_info` (oneAPI >= 2024.x), event profiling on in-order queues, and
  `ext_oneapi_submit_barrier` (2024.1+). SYCL graph and async-alloc extensions (ggml-sycl.cpp:281,4602) interact with MUL_MAT_ID (graphs get disabled).
  Pin the oneAPI version used for the B50 build; dpct headers in `ggml-sycl/dpct/`.
- **Numerics**: CUDA doc states results follow ggml-cuda not CPU bitwise; same for SYCL. Add a tolerance test, not bitwise.
- **Sink assumptions** that must still hold: `READY_FIRST=1`, <=16 slots, contributions rounded identically (weight multiply rounded separately),
  `finish` writes only hit rows (`cpu-sink-vram.inc:455`), `begin` quiesces uploads (`vram-tier-api.h:272`).
- **Licensing**: Apache-2.0 for the fork; ggml-sycl files are MIT/Apache-with-LLVM-exception (headers in mmvq.hpp:1-11): compatible.

## 6. Cheapest first experiment (if only 1 day)
Stage 0 on the B50 plus a microbenchmark that calls `ggml_sycl_mul_mat_vec_q_id` over a USM arena of 16 Q4_K experts (hidden=768-2048) to
measure per-layer decode time vs the CPU sink's `compute_us`. That number decides whether the Stage A investment pays off.
