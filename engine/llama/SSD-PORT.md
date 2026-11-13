# SSD expert sink + SYCL VRAM tier: port from InferSSD into the combo tree

Source: `engine/inferssd/engine` (wici-ai/inferssd @ 03b8d20a, Apache-2.0, plus our SYCL tier stages A/C, IQ formats,
host budget; see `engine/inferssd/SYCL-TIER.md`). InferSSD's own llama.cpp base is upstream f42e29fd (b8961); the hook
list below was taken from a blob-by-blob diff of `engine/inferssd/engine` against that base, not from line numbers.
Target: this tree (combo llama.cpp, MIT, base wt-combo 59945a57a). Licences: `licenses/LICENSE-inferssd`,
`licenses/NOTICE-inferssd` (InferSSD's LICENSE and NOTICE, verbatim). Copied files keep their SPDX headers.

## 1. Copied verbatim (no edits unless listed in section 3)

| path (same in both trees) | role |
|---|---|
| `ggml/src/ggml-ssd/` | settings registry/parser, telemetry, host arbiter/ledger/budget, read rings (io_uring, pool), store index (c0), stream runtime, GPU provider/tier ABI headers |
| `ggml/src/ggml-cpu/ssd/` | CPU sink executor (decode), grouped CPU prefill, VRAM-tier bridge (`cpu-sink-vram.inc`), API table |
| `ggml/src/ggml-sycl/ssd/` | SYCL VRAM expert tier: provider, tier (stage A refill + stage C pinned), decode engine, slot table |
| `src/ssd/` | llama-side: options/context owner, model adapter (architecture rules), sink runtime/graph node, deferred-expert index helpers, page drop |
| `include/llama-ssd.h` | C API: options, phase transition, preload, host reservations |
| `common/inferssd/options.{h,cpp}` | `--ssd-*` option names, `common_ssd_prepare`, schema printer |
| `tools/server/inferssd/runtime.h` | server phase-transition and preload helpers |
| `tools/server/server-ssd-reservation.h` | RAII host reservation / memory-change notifier |

Not copied (not needed for the sink/tier or replaced by combo's own code): InferSSD's chat templates, reasoning budget,
prompt cache on disk, usage records, checkpoint helpers, inferssd-probe, expert-pack tool, CUDA tier, Metal/Vulkan
changes, DeepSeek-V4/V4.1/Muse graphs (combo has its own), `src/inferssd/state-*`, InferSSD's qwen4exp graph (combo's
qwen4exp is kept; only the prefetch hint is added).

## 2. Build

- `LLAMA_SSD_STORE` (top-level option): **OFF by default here** (InferSSD: ON). OFF still compiles the ggml-ssd core,
  the CPU sink and all hooks (inactive without `--ssd-*` options); it leaves out the store index
  (`ggml-ssd-c0-store`) and the SYCL tier. SSD builds use `-DLLAMA_SSD_STORE=ON`, which also turns on
  `GGML_SYCL_SSD_TIER` (follows `LLAMA_SSD_STORE`).
- Build script: `engine/build-ssdport.sh` (runs inside image `dfd8e9bfdc67`, engine/llama mounted at /src): master
  `build-ae` flags (`GGML_SYCL=ON`, icx/icpx, `GGML_SYCL_F16=ON`, `GGML_SYCL_DEVICE_ARCH=bmg_g21`, `GGML_NATIVE=ON`,
  `GGML_BACKEND_DL=OFF`, `LLAMA_BUILD_TESTS=ON`, Release) + `-DLLAMA_SSD_STORE=ON`, output `build-ssd/`.
- `engine/llama/vendor/` is git-ignored by the repo's top-level `.gitignore` (`vendor/`): a fresh worktree has none and
  configure fails at `add_subdirectory(vendor)`. Copy it from a checkout that has it (identical to wt-combo's).

## 3. Hooks re-applied by hand (InferSSD file -> combo file)

ggml:
- `ggml/src/CMakeLists.txt`: `add_subdirectory(ggml-ssd)` before the CPU backend.
- `ggml-cpu/CMakeLists.txt`: links `ggml-ssd`, adds `ssd/cpu-sink.cpp`, `ssd/cpu-prefill.cpp`.
- `ggml-cpu/ggml-cpu.cpp`: InferSSD's hunks applied as a patch (clean): `ggml_backend_cpu_ssd_api_v2` table,
  `ggml_backend_cpu_set_ssd_runtime_services`, kimi_* proc addresses, work-buffer host admission (only with SSD
  services; without them the original free-before-grow path is kept). Not taken: the `graph_reserve` iface member.
- `ggml-cpu/arch/x86/quants.c`, `quants.h`: `ggml_vec_dot_mxfp4_q8_0_2x/_4x` copied (used by the grouped CPU prefill).
- `ggml-sycl/CMakeLists.txt`: `GGML_SYCL_SSD_TIER` option, tier sources, `-ffp-contract=off` for `sycl-tier.cpp`.
- `ggml-sycl/ggml-sycl.cpp`: `ggml_backend_ssd_provider_v1` from `reg_get_proc_address`; `GGML_SYCL_PINNED_ADD/SUB`
  on every `malloc_host`/`free` of `ggml_sycl_pool_host` (combo's pool has 2 alloc + 3 free sites vs InferSSD's 1 + 1).
- `ggml-sycl/mmvq.{cpp,hpp}`: `ggml_sycl_mul_mat_vec_q_one_iq` appended (calls the existing static IQ kernels;
  signatures checked identical). The decode engine's fused path uses combo's `ggml_sycl_mul_mat_vec_q_id`
  (same signature as InferSSD's).
- `ggml/include/ggml-backend.h`, `ggml/src/ggml-backend.cpp`: `ggml_backend_sched_prepare_graph`,
  `_reserve_prepared`, `_alloc_prepared`, `_set_host_prefault`, `_set_auto_reserve`, `_set_ssd_runtime`,
  `_kimi_set_profile_phase`, `_kimi_copy_stats_get`, the hooks table; `auto_reserve` refusal in `alloc_splits`;
  prepared-graph guards in `alloc_graph`/`graph_compute_async`; hooks `reset` in `sched_reset`. All defaults unchanged.
  Not taken (see gaps): drive-home weight assignment/split/copy (`drive_home`, `copy_dense`), pass 4b (in-place view
  backend), the non-weight-src op offload rule, `GGML_SCHED_DEBUG` cause strings, `ggml_backend_sched_kimi_set_dense_decode`
  (a no-op in InferSSD), backend `graph_reserve` scratch sizing.
- `ggml/include/ggml-alloc.h`, `ggml/src/ggml-alloc.c`: InferSSD's hunks as a patch (clean): host COMPUTE prefault and
  `auto_reserve` (defaults 0 / true).

llama:
- `include/llama.h`: `llama_model_params.defer_experts` (default false), `llama_context_params.ssd_options` (default
  nullptr). `include/llama-ssd.h` installed with the public headers.
- `src/CMakeLists.txt`: `ssd/*.cpp` in the core (non-unity) sources, `../ggml/src` and `../ggml/src/ggml-cpu` include
  dirs, links `ggml-ssd` (+ `ggml-ssd-c0-store` and `LLAMA_SSD_STORE=1` with the store).
- `src/llama-model-loader.{h,cpp}`: `llama_file_range`, `llama_expert_tensor_index`, `defer_experts`,
  `map_deferred_experts`, `build_expert_tensor_index/should_defer_expert_mmaps/drop_mmap_expert_pages` (bodies in
  `src/ssd/model-source.cpp`); `create_tensor` keeps deferred routed experts on `ggml_backend_cpu_buffer_type()` before
  any override. The loader constructor is unchanged: `llama_model_load` sets `ml.defer_experts` after it.
- `src/ssd/model-source.cpp` (copied file, edited): `hparams.n_layer` -> `hparams.n_layer_all` (a method in this tree;
  `_all` also covers the MTP layer's experts); `mapping_range_encloses_experts` dropped (this tree's
  `get_mapping_ranges` already excludes other contexts' tensors).
- `src/llama.cpp`: expert index built after `load_hparams` when `defer_experts` and mmap.
- `src/llama-model.{h,cpp}`: defer probe after the layer device assignment (mlock / check_tensors disable it);
  `init_mappings(!defer)`, expert ranges kept in pimpl, pages dropped after `load_all_data`; `file_mapped`,
  `drop_expert_mmap_pages_after_prompt`.
- `src/llama-mmap.{h,cpp}`: `dontneed_fragment` (POSIX madvise DONTNEED + posix_fadvise on a dup'ed fd; Windows
  VirtualUnlock; others throw). Not taken: `advise_random_fragment`, `llama_prefetch_rows` (InferSSD PLE/Engram; combo
  has its own lazy ranges).
- `src/llama-graph.{h,cpp}`: `llm_graph_params.cpu_sink_*` (+ `allow_reuse`), `llm_graph_result.cpu_sink_nodes`
  (out-of-line destructor), `llm_graph_context.cpu_sink_*` and `cpu_sink_prefetch_hint`, `build_moe_prefetch_hint`
  (hint width `n_expert_used_max()`), the sink branch in `build_moe_ffn` right after the routing weights (before combo's
  MoE-cache slot lookup). Added glue: refusal of Hadamard-rotated experts (combo-only feature the sink cannot apply).
- `src/models/qwen4exp.cpp`: prefetch hint around `build_moe_ffn` in `build_layer_ffn` (as InferSSD's qwen4exp).
  `ssd_hc_fused` not ported (combo's qwen4exp keeps its own fused-op selection).
- `src/llama-context.{h,cpp}` (header keeps forward declarations only, so other TUs need no ggml-ssd include path):
  - construction: `ssd_runtime` from `ssd_options` for `LLAMA_CONTEXT_TYPE_DEFAULT` only; sink checks (architecture
    rule, `-np 1`, ubatch bound) plus glue: refused together with `--moe-cache`; backend attach, CPU sink runtime over
    the main layers (`n_layer()`, not the MTP layer), CPU API table check, host budget configuration, services attach,
    `prepare_dense`; `reserve_tier` after the first `sched_reserve`.
  - `sched_new`: stream hooks attached to every new scheduler. `sched_reserve`: one-token reserve in the sink's decode.
  - `moe_prefill_phase_workspace` (request phases), `reserve_compute_graph` (host admission of compute buffers),
    `ssd_preload`, `routed_experts`, `llama_prefill_ubatch_search`, dense-stream meter, `discard_failed_graph`.
  - `process_ubatch`: multi-token decode warning, admitted allocation, per-token `begin`, discard on failure (sink only).
  - `decode`: decode-token / non-decode phase around `sched_reserve`, prompt page drop. `encode`: non-decode begin.
  - `graph_params`, `graph_compute` (sink executor prepare, decode threads, profile phase, telemetry),
    `graph_reserve` (admission + reset), `synchronize`/`get_logits*` telemetry, `set_warmup` off with the sink,
    `output_reserve` admission.
  - C API: `llama_ssd_prefill_phase`, `llama_ssd_preload`, `llama_ssd_host_reserve/_finish`,
    `llama_ssd_host_note_memory_change`. `llama_init_from_model` runs InferSSD's environment guard only when
    `ssd_options` is set.
common / server:
- `common/common.{h,cpp}`: `ssd_*` params, `defer_experts`; `cparams.ssd_options`. Glue: SSD options nulled in the
  fit's measurement contexts and its draft cparams; `common/speculative.cpp` nulls them for draft/MTP contexts.
- `common/arg.cpp`: `--ssd-schema`, `--ssd-settings`, `--ssd-telemetry`, one `--ssd-<key>` per
  `ggml-ssd/settings/registry.def` entry (X-macro), `--defer-experts` (also disables warmup); `common_ssd_prepare`
  after parsing. InferSSD's `--version` rename and other non-SSD argument changes not taken.
- `common/inferssd/options.cpp` (copied, edited): the environment guard runs only when an SSD option is given.
- `tools/server/server-context.cpp`: preload after `common_context_can_seq_rm`, `request_begin` (prompt and prefill
  token counts) once the prompt-cache reuse is decided, `prefill_done` before `SLOT_STATE_GENERATING`, `request_end` in
  `server_slot::release` (exactly once per opened request).

## 4. Behaviour differences from InferSSD

- Decode keeps the configured `n_ubatch` (InferSSD sets it to 1). The one-token decode reserve still comes from
  `kimi_cpu_sink_reserve_tokens`. Effect: a multi-token batch in decode (an MTP draft to verify) stays one ubatch, is
  not a sink node, and runs MUL_MAT_ID over the mapped experts (logged once: `[kimi_cpu_sink] n_tokens=... in decode
  runs ggml's MUL_MAT_ID`). The sink treats that batch as a non-decode phase boundary (InferSSD semantics for >1-token
  batches).
- No reserve horizon: graphs reserve the full `n_ctx` (this tree's memory modules have no `init_reserve`), so the
  attention compute buffers are larger than InferSSD's for long contexts and leave less VRAM to the tier.
- No prompt-output sizing (combo's own `n_outputs_max` applies).
- MTP draft context and draft models: no SSD runtime; the MTP layer's experts (blk.48 on Flash-Next) run MUL_MAT_ID
  over the mapped (deferred) experts.
- Settings `model.hc_fused` and `model.engram_prefetch` parse but have no effect here.

## 5. Known gaps

1. Multi-token MTP verify batches do not go through the sink (see 4). Out of scope.
2. Dense-from-drive streaming (`drive_home`/`copy_dense`, DENSE_HOMES) not ported to this scheduler. It needs a GPU
   transport, which the SYCL provider does not have (`transport = nullptr`), so it could not fire on SYCL anyway.
3. Server host-memory notifications around prompt cache / checkpoints (`llama_ssd_host_note_memory_change`) and the
   checkpoint room reservation (`server-ssd-reservation.h` is copied but unused): combo's prompt-cache/checkpoint code
   differs; only the ledger's learning accuracy is affected.
4. InferSSD's precompute/rollback memory API, failed-ubatch metadata undo, and `llama_decode`/`llama_encode` exception
   wrappers not taken (combo behaviour kept): an SSD refusal at graph build (e.g. unsupported expert layout) throws out
   of `llama_decode`.
5. Everything is compile-checked only; nothing was run on a GPU or with a model.

## 6. Build result

`engine/build-ssdport.sh llama-server` through evalq job `0042-0171-ae-build-ssdport-2` (2026-11-13, 420 s, rc 0):
`build-ssd/bin/llama-server` plus `libggml-{base,cpu,sycl}.so`, `libggml.so`, `libllama.so`, `libllama-common.so`,
`libllama-server-impl.so`, `libmtmd.so`. CMake cache: `LLAMA_SSD_STORE=ON`, `GGML_SYCL_SSD_TIER=ON`,
`GGML_SYCL_DEVICE_ARCH=bmg_g21`. New warnings only in copied code, as in InferSSD (missing prototypes in
`sycl-tier.cpp`/`provider.cpp`, a missing field initializer for the sink activation, an unreachable `return`).
Smoke (container without GPU, no model): `--help` lists every `--ssd-*` option, `--defer-experts`, `--fit`,
`--no-repack`, `--cache-ram`; `--ssd-schema` prints the schema; a full SSD flag set parses and reaches backend init
(which aborts there for lack of a GPU, exactly like master's build-ae binary); `--ssd-vram-budget bogus` is refused
("expected unsigned decimal integer").
Image: `autoengine-llama:<sha>-ssd` = `engine/images/llama-ae.Dockerfile` (FROM `llama-sycl:459ab1cd-combo-b50`,
`COPY bin/ /app/`) with build context `build-ssd/` (its `.dockerignore` keeps only `bin/`).

## 7. GPU validation (not run; what to check)

Flags as the InferSSD tier runs (state/iterations/015r): `/app/llama-server -m <shard1> -np 1 --ssd-expert-source
'["<shard1>", ...]' --fit off --defer-experts --no-repack --cache-ram 0 --ssd-host-headroom-mib 22528` plus
`--ssd-vram-budget <bytes|auto>` (and `--ssd-vram-budget-pinned 0|<bytes>|auto` for the second card). `-np 1` is
required here (combo's server defaults to more slots; the context refuses with "SSD CPU experts require --parallel 1").
Do not combine with `--moe-cache` (refused).

Load (stderr), in order:
1. `load_tensors: defer expert mmap probe: defer_experts=1 use_mmap=1 expert_ranges=N dense=... GiB deferred=... GiB active=1`
2. `load_tensors: keeping deferred expert tensors in mapped CPU buffers (arch=qwen4exp)`
3. `load_tensors: dense parameters loaded, expert mmap pages deferred/dropped (dense ... GiB, deferred ... GiB)` and a
   CPU_Mapped buffer holding the experts; host RSS stays near the dense size.
4. `[ssd.settings] {...}` with `expert.source` = the shards and the budgets given; then `[ssd_host] budget_mib=...`.
5. `[ssd_sycl_tier] event=create device=0 ...` (provider found); with a second card and pinned budget, `stage=C`.
6. `[kimi_cpu_sink] enabled ring_experts=8 ... epoch=...` (first graph that has sink nodes).
7. `[ssd_sycl_engine] format=.../... ` and `[ssd_sycl_tier] event=format_path format=iq4_xs/... path=gpu ...` per expert
   format (IQ formats take `mmvq_iq_per_expert`); `event=unsupported_format` means that layer stays on the CPU sink.
8. `[kimi_cpu_sink_phase] decode_active=1` and `[kimi_cpu_sink_decode_reserve] tokens=1 configured_ubatch=...`
   (preload, before any request), then `[kimi_cpu_sink_preload] layers=48 ...`.
Per request:
9. `[kimi_cpu_sink_phase] decode_active=0`, `[kimi_cpu_prefill_graph] event=activate requested_tokens=P selected_ubatch=P`
   (or `event=fallback` with a smaller ubatch if VRAM is short), `[kimi_cpu_prefill_layer] layer=0 n_tokens=...` once.
10. after the prompt: `[kimi_cpu_prefill_graph] event=release ... decode_graph_restored=1`, `decode_active=1`.
11. decode: `[ssd_sycl_tier] event=allocated device=0 slots=N ... arena_mib=...`, then `event=first_gpu_launch`;
    `[kimi_cpu_sink_layer] layer=0 calls=1 ...` (first call); periodic `[ssd_sycl_tier] event=report ... gpu_hits=...`
    growing, `uploads` flattening.
12. with `--spec-type draft-mtp`: one `[kimi_cpu_sink] n_tokens=K in decode runs ggml's MUL_MAT_ID over the mapped
    experts` (expected, the known gap); the draft context logs no `[ssd.settings]` line of its own.
Failure signals: `event=disabled reason=...`, `layer N: ... not supported` (sink refusal), `host budget refused`,
`VRAM tier phase completion failed`, `async SYCL error`, `GPU tier:` errors, `CPU sink layer=... failed`.
Checks: (a) same prompt, greedy, `--ssd-vram-budget 0` (CPU sink only) vs the tier vs InferSSD's
`autoengine-sycl:49472d7-b50` on the same file: first tokens identical or within MMVQ noise; (b) decode t/s vs InferSSD
015r (parity is the goal of this port) and vs combo without SSD flags; (c) with no SSD flags the binary behaves as
`autoengine-llama:44a3cbb-b50` (no `[ssd.*]`/`[kimi_*]` lines at all); (d) `SSD_SYCL_TIER_VERIFY=1` rel errors about
1e-3; (e) draft-mtp runs complete with correct text (verify via MUL_MAT_ID).
