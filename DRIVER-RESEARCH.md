# B50 driver and runtime research (b50-haiku-driver)

Date: 2026-11-12. Scope: read-only research. No sudo, no GPU jobs, no container or host changes. Every candidate below needs a GPU A/B run by the lead before it is kept.

## 1. Version inventory

### Host (MS-02)

| item | value | source |
|---|---|---|
| kernel | 7.0.0-42-generic | `uname -r` |
| GPUs | 2x Intel Arc Pro B50, Battlemage G21, PCI 8086:e212, at 04:00.0 and 08:00.0 | `lspci`, `/sys/bus/pci/devices` |
| driver | `xe`, bound on both cards; `force_probe` empty (native probe) | `/sys/module/xe/parameters` |
| ReBAR | VRAM BAR (`resource2`) is 16 GiB on both cards, so the full BAR is exposed | `/sys/bus/pci/devices/*/resource2` |
| GuC / HuC / DMC | `bmg_guc_70.bin.zst`, `bmg_huc.bin.zst`, `bmg_dmc.bin.zst` (version not readable without root) | `/lib/firmware/xe` |
| firmware package | linux-firmware 20260319.git217ca6e4 | `dpkg -l` |
| userspace GPU runtime | none installed on the host; the runtime lives only inside the engine images | `dpkg -l` |
| io_uring | `kernel.io_uring_disabled = 0` (not blocked by the kernel) | `/proc/sys/kernel/io_uring_disabled` |
| docker | 29.9.2; seccomp `builtin` (default profile), apparmor default | `docker info` |
| PCI topology | the two cards sit under different root ports (00:06.0 and 00:06.1), so there is no shared switch | `readlink -f` |

### Engine images (`llama-sycl:459ab1cd-combo-b50`, the same family as `dory` and `autoengine-sycl`)

| component | in image | latest upstream (checked 2026-11-12) |
|---|---|---|
| oneAPI DPC++ / icx | 2026.1.1 | 2026.1 is the newest in the image; no newer release checked |
| compute-runtime (libze-intel-gpu1, intel-opencl-icd, intel-ocloc) | 26.18.38308.1 | **26.40.40196.8** (2026-11-03) |
| Intel Graphics Compiler (IGC) | 2.34.4 | **v2.42.6** (2026-10-26) |
| gmmlib | 22.10.1 | intel-gmmlib-22.10.2 (named in the 26.40 release) |
| Level Zero loader (libze1) | 1.32.0 | **v1.35.0** (2026-10-26) |
| Unified Runtime adapters | `libur_adapter_level_zero` (v1) and `_v2`, both 0.12.0 | n/a |
| MKL SYCL | 2026.1.0 | n/a |
| llama.cpp base | upstream 459ab1cd (combo); local `llama-upstream/src` is `b50-master` at e97638707, a shallow clone | upstream master is far ahead |

Compute-runtime 26.40 release notes list version bumps but no fix descriptions. The fix for the cross-card copy abort (section 3, #556) is not named in them. So any runtime upgrade is a test, not a known fix.

## 2. The per-switch sync, traced in source

Source: `llama-upstream/src/ggml/src/ggml-sycl/ggml-sycl.cpp`.

- `ggml_backend_sycl_buffer_cpy_tensor()` (around line 1080) calls `queues_wait_and_throw()` on the destination device **before every cross-card copy**. That is an explicit full-queue sync per copy, on top of any sync in the copy itself.
- `dev2dev_memcpy()` (line 1012) selects by `GGML_SYCL_DEV2DEV_MEMCPY` (`common.hpp:193-197`):
  - `0` (default, `DEV2DEV_MEMCPY_SYCL`): SYCL peer memcpy **only if** `ext_oneapi_can_access_peer` is true. Otherwise it falls to host staging.
  - `1` (`DEV2DEV_MEMCPY_L0`): direct Level Zero copy. Each copy creates an immediate command list, appends one memory copy in synchronous mode, and destroys the list. It is used only when both cards are `l0_discrete_gpu`.
  - `2` (`DEV2DEV_MEMCPY_FORWARD`): **host staging, always** (`memcpy_host_forward`: malloc, a blocking device-to-host copy, a blocking host-to-device copy, free).
- `memcpy_host_forward()` (line 1000) does two blocking copies and one malloc per cross-card tensor.

**Consequence.** Every experiment in `ITERATIONS.md` that used `GGML_SYCL_DEV2DEV_MEMCPY=2` ran the host-staged path. The owner notes say there is no peer access, so the default `0` also falls to host staging. That explains why 004c ("DEV2DEV=2") changed nothing: 2 and 0 are the same code path here. **Mode `1` (direct L0 copy) has not been tested in any note I could find** (grep for `DEV2DEV_MEMCPY=1` found nothing).

## 3. Cross-card copy crash (abort at cmdlist_hw.inl) and the adapter switch

- Upstream issue oneapi-src/level-zero#556 (opened 2026-11-08, still open) reproduces the same two-card host/device memcpy pattern that llama.cpp PR #30956 uses. It was found on BMG580 and B70. Results:
  - with the v2 adapter (default in their report), it aborts at `neo/level_zero/core/source/cmdlist/cmdlist_hw.inl:3748`;
  - with the v1 adapter, it runs, but the leak checker reports zeEvent leaks (`zexCounterBasedEventCreate2 = 0`, `zeEventDestroy = 15`, leak = 8).
- Our image has the same abort at `cmdlist_hw.inl:3310` on tensor split (`research/measured.md`, line 121). The env var name in our image is **`SYCL_UR_USE_LEVEL_ZERO_V2`** (from `libsycl` strings). The issue text says `UR_LOADER_USE_LEVEL_ZERO_V2`; the name in our image is the one to use.
- We have not tested the v1 adapter on our cards for the tensor-split path. The leak in v1 may not matter for our path: the L0 copy (mode 1) passes a null event, and the host-staging path uses SYCL waits. Needs a GPU run to settle.

## 4. Ranked table

Cheap userspace env-flag tests come first. Each row needs a GPU A/B with a `-sm layer` control on the same model.

| # | problem | candidate fix | userspace / host | exact change | evidence and link | expected gain | risk / rollback |
|---|---|---|---|---|---|---|---|
| 1 | Cross-card copies go through host RAM (2 blocking hops + malloc); "DEV2DEV=2" was the same path | Direct L0 copy path | userspace (env) | `GGML_SYCL_DEV2DEV_MEMCPY=1` with `-sm tensor`; control = `-sm layer` | `ggml-sycl.cpp:1012-1058`, `common.hpp:193`; #556 (the copy pattern can abort on v2) | Unknown. Host staging is the only path measured so far, and the per-switch sync is the main suspect (ITERATIONS 004c). Gain could be large if the sync dominates, zero if the L0 path also syncs | Crash (abort) on v2. Roll back by unsetting the env. Run with flag 2 vs 1 on the same build |
| 2 | Abort on cross-card memcpy with the v2 adapter (`cmdlist_hw.inl`) | Force the v1 adapter for the same run | userspace (env) | `SYCL_UR_USE_LEVEL_ZERO_V2=0`, combined with row 1 | #556 (v2 aborts, v1 runs with event leaks) | Makes tensor split runnable on the combo image; speed unknown | zeEvent leak on v1. Watch RSS and the leak counter (`UR_L0_LEAKS_DEBUG=1`) over a long run. Roll back by unsetting |
| 3 | Per-copy `queues_wait_and_throw()` on the destination device | Patch the fork: drop the full-queue wait and order the copy with events | host-side code patch (our fork; not an env) | edit `ggml-sycl.cpp` near line 1080; keep the wait under a flag until verified | source trace in section 2 | Removes a sync per cross-card copy (~64 per token on the 9B hybrid per ITERATIONS 004) | Ordering bug would show as wrong output. Gate with the existing quality check (G1/G2 + smoke) |
| 4 | Upstream #30956 "fast ggml_sycl_comm_exchange" (+19 % PP for `-sm tensor`) | Already merged upstream (2c93f0b6, 2026-11-02) and **in our combo base 459ab1cd** | nothing to add | none. Confirm the flag path still uses it after the combo patches | gh: ggml-org/llama.cpp#30956 | +19 % PP on tensor split (upstream B70 measurement) | Already in the image; the crash above is separate |
| 5 | Upstream #32058 "comm_exchange_fast() V2 + Intel leak stopgap + nsm Xe2/B70 fix" (open, 2026-11-12) | Port it when it merges | userspace (fork patch) | cherry-pick when merged; G21 nsm values are "placeholders, untested" | gh: #32058 body | More gain on tensor split (scales with allreduce frequency) | Open PR, may change. Includes a memory-leak workaround for #556 |
| 6 | GPU0 out-of-memory on a large PP buffer | Refuse over-VRAM allocations cleanly (merged #31285) rather than overcommit and crash | userspace; already in combo base 818ac6b0 | keep `GGML_SYCL_ALLOW_VRAM_OVERCOMMIT` unset (default refuse). Lower `-ub` (micro-batch) to shrink the compute buffer | `ggml-sycl`: `GGML_SYCL_ALLOW_VRAM_OVERCOMMIT` in #31285 body; `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS` also exists in the adapter | Turns a crash into a clean error. Only a smaller `-ub` or a smaller model actually fixes the OOM | Overcommit path crashes the host (per #31285 kernel panic report). Do not set the override |
| 7 | Per-switch sync from graphs and immediate lists | Test graph mode and immediate command lists | userspace (env) | `GGML_SYCL_ENABLE_GRAPH=1` (default 0); `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0` and `=1` (default not confirmed from strings) | `ggml-sycl.cpp:436` (graph default 0); gh #31208 (graphs on fattn-mkl path, B70 numbers, unmerged) | Unknown on BMG. Prior notes say keep graphs off (PORT-CANDIDATES #31037) | Graph bugs; rollback by unsetting |
| 8 | Newer runtime may carry cmdlist and copy fixes | Rebuild the engine image on compute-runtime 26.40, IGC 2.42.6, L0 loader 1.35.0 | userspace (image rebuild; lead applies) | packages as in section 1 | release tags in section 1. No fix list in the release notes | Unknown; could fix row 2 and row 7 | Image change: needs the normal engine A/B and a rollback to the 26.18 image (keep it tagged). Do not change host packages |
| 9 | XMX/DPAS use is unconfirmed | Confirm with a profile, not a guess | userspace check (GPU run by lead only) | build flags already on in the combo image: `GGML_SYCL_SUPPORT_XMX`, `GGML_SYCL_ENABLE_XMX_ESIMD=1`, `GGML_SYCL_ENABLE_DNN=1`, `GGML_SYCL_FA_DPAS`, `GGML_SYCL_XMX_MAX_COLS=80` (default). Multi-column XMX (#29864) is in the base (d81d0d8f) | `research/measured.md:129`; `common.hpp:245`; gh #29864 | None until measured | Profiling needs a GPU run (lead). Not a fix |
| 10 | BMG-specific attention vector size | Port upstream #25205 (`fattn_vec_nthreads` 256 for Battlemage) | fork patch (small) | add the option; checked: not in `b50-master` (`git grep VEC_NTHREADS HEAD`: no match) | gh #25205 (merged 2026-07-14) | Possible FA gain on BMG decode, unmeasured | Low risk; keep behind a flag |
| 11 | io_uring blocked by seccomp (pread fallback in use) | Custom seccomp profile allowing io_uring_setup, io_uring_enter and io_uring_register for the engine container | container config (owner; not a host change) | `--security-opt seccomp=<profile>` on the engine container | host: `kernel.io_uring_disabled=0`; docker seccomp `builtin` | Small: SSD-tier reads only. Not a sync bottleneck | Widens the container's syscall set. Owner decision |
| 12 | P2P between the two cards | Peer access (`zeDeviceCanAccessPeer`) | no fix found | none | Searches found nothing on B50 P2P. The fork's own check (`ext_oneapi_can_access_peer`) falls back to host staging, which implies peer access is false in practice | None | Would need a driver change; not pursued |
| 13 | ReBAR | Already on | none | none | 16 GiB `resource2` on both cards | none | none |
| 14 | Host kernel / xe / firmware | No candidate supported by the evidence | host-level | none without owner approval | `uname`, `/sys/module/xe`, firmware package | none | Any change needs owner approval |

## 5. Recommended order for the lead

1. Row 1 and row 2 together, as a 2x2 with `-sm layer` as the control (mode 0 and 1, adapter v2 and v1), on one 9B model and one MoE. Watch for aborts and check the leak counter.
2. Row 7 (graph and immediate lists) as a separate A/B, one variable at a time.
3. If row 1 or row 2 shows a gain, row 3 (remove the per-copy wait) is the next code change; test it behind a flag.
4. Row 8 (image rebuild on newer runtime) is a larger change: run it only after 1 to 3, and keep the 26.18 image.
5. Row 5 (#32058) is worth watching; port it once it merges.

## 6. Open items (not settled here)

- Whether `DEV2DEV_MEMCPY=1` is faster than host staging on our cards. Needs a GPU run.
- Whether v1 or v2 adapter is the default in the combo image at runtime (the strings show both exist; the default is in code, not confirmed).
- Whether compute-runtime 26.40 fixes the `cmdlist_hw.inl` abort. The release notes do not say.
- XMX/DPAS use during decode. Needs a profile (unitrace/VTune) run by the lead.
- Peer access on these two cards. Needs the lead to query `ext_oneapi_can_access_peer` on a live device. This was not done here.

## Sources

- ggml-org/llama.cpp #30956 (merged, in base): https://github.com/ggml-org/llama.cpp/pull/30956
- ggml-org/llama.cpp #32058 (open): https://github.com/ggml-org/llama.cpp/pull/32058
- ggml-org/llama.cpp #31285 (merged, in base): https://github.com/ggml-org/llama.cpp/pull/31285
- ggml-org/llama.cpp #31208 (open): https://github.com/ggml-org/llama.cpp/pull/31208
- ggml-org/llama.cpp #25205 (merged): https://github.com/ggml-org/llama.cpp/pull/25205
- ggml-org/llama.cpp #29864 (merged, in base): https://github.com/ggml-org/llama.cpp/pull/29864
- oneapi-src/level-zero #556 (open): https://github.com/oneapi-src/level-zero/issues/556
- intel/compute-runtime releases: https://github.com/intel/compute-runtime/releases
- intel/intel-graphics-compiler releases: https://github.com/intel/intel-graphics-compiler/releases
- oneapi-src/level-zero releases: https://github.com/oneapi-src/level-zero/releases
- Web search (standard) found no B50 P2P or B50 multi-GPU benchmark data; the B50-specific claims above are from repo sources, not web results.
