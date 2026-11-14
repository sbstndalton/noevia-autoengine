# R2 audits (council r2 item 12): queues/events, copy engine, upstream SYCL diff, AOT spills

Worker r2-audits (Opus medium), branch `r2-audits` off master 7715483, 2026-11-14. No model loads. The tree read
here is `engine/llama` on master; the binary read is `/app/libggml-sycl.so` from the frozen image
`autoengine-llama:51da580-live`. GPU numbers come from one evalq job, 0042-0543 (query plus a tiny-kernel launch
benchmark, no model, 15 s), in section 5.

## Summary

| Part | Answer | Effect on other items |
|---|---|---|
| (a) queues | Every ggml-sycl "stream" (8 per device) is the **same in-order queue**: `dpct::get_device(i).default_queue()`. No out-of-order queue is used. The dpct helper also builds one out-of-order queue per device and never uses it. | research-2 #2's precondition holds (in-order everywhere). Its suspected cause, an out-of-order queue, is absent. |
| (a) events | Events that are kept are all waited on, or only feed device-side barriers. The one real defect is latent: `ggml_backend_sycl_event_wait` is a **host** wait. It is unused in our configs. Every launch (485 call sites) drops a returned `sycl::event`, and none uses the no-event free functions. | Measured (§5): no-event launch saves only 0.23-0.25 µs per launch (~0.5 ms/token upper bound). **research-2 #2 dropped.** |
| (b) copy engine | **Yes.** Both B50s expose a copy-only queue group at ordinal 1. Seen in the b50-link trace (`copy_only_ordinals` mask 2 on both cards) and in the SSD tier log (`copy_ordinal=1`). SYCL itself opened only ordinal-0 (compute) immediate lists in the traced 27B run, so every SYCL memcpy shares the compute engine. | r1 item 10: overlap needs our own L0 list on ordinal 1 (b50-link's ring already does this, `ring.rs` `copy_ordinal`). A second SYCL queue will not get a blitter. Probe (§5): 1 copy-only queue per card, plus the 1 compute queue. |
| (c) upstream | Our base is upstream 459ab1cdd (2026-11-11) plus #31873, #32058 and #31428. Upstream master (32bdc3a89, 2026-11-14) has 5 commits in `ggml/src/ggml-sycl` since then. **None touch MUL_MAT_ID.** #29809 (MXFP4 MoE) was merged 2026-10-10, before our base, so we have it. | No port for MUL_MAT_ID. Open PR #31998 (IQ4 reorder) is already ported (`iq4reorder`, ABAB 0539 queued). |
| (d) spills | Hot decode kernels have **no spills** and none runs at SIMD 8. The **joint_matrix fused/grouped dequant GEMMs spill about 25 KB per thread at 256 GRF**. Flash-Next's prefill runs them for its 29 IQ2_* up/gate layers, because the ESIMD grouped kernel has no IQ2_* path. | New env-only A/B for r1-flagsweep-fn (§4.3). Possible ESIMD IQ2_* port later. |

## 1. (a) Queue kinds and events

### 1.1 Queues
- `common.hpp:506-508`: `ggml_backend_sycl_context::stream(device, s)` returns `&dpct::get_device(device).default_queue()`
  for every `s` in 0..7. `GGML_SYCL_MAX_STREAMS` (presets.hpp:16) is therefore one queue per device, not eight.
- `dpct/helper.hpp:731`: `default_queue()` is `in_order_queue()`. `init_queues()` (`:793-797`) creates `_q_in_order`
  with `property::queue::in_order()`, plus an out-of-order `_q_out_of_order` that nothing in ggml-sycl uses (grep:
  no `out_of_order_queue` caller).
- `DPCT_PROFILING_ENABLED` is never defined, so no queue carries `enable_profiling`. Events carry no timestamp cost.
- Host malloc/free use `dpct::get_in_order_queue()` (common.cpp:40-59). oneDNN/oneMKL get the same queue through
  `make_engine(q)`. The SSD tier's upload ring (b50-link) uses its own L0 immediate list (in-order flag) on the copy
  ordinal. b50link.cpp and the `-sm tensor` exchange use the two devices' default queues.
- Frozen env: `SYCL_ENABLE_DEFAULT_CONTEXTS=0` and nothing else UR-related, so the adapter is the runtime's
  default. Section 5 benchmarks that default only.

### 1.2 Events that are kept
| Site | What is kept | Waited? |
|---|---|---|
| ggml-sycl.cpp:764-790 `host_staging.events` | per pinned staging slot | yes, reuse guard and `drop_host_staging` |
| ggml-sycl.cpp:1600, 3875, 4002 `extra->events[i][is]` | `-sm row` split-buffer barriers | device-side `submit_barrier({ev})`. Only the row-split buffer creates them, and we never run `-sm row` |
| ggml-sycl.cpp:4633 reorder `event` | reorder copy | waited when `g_ggml_sycl_use_async_mem_op` is off, else in-order |
| ggml-sycl.cpp:7337 `event_record` | marker barrier | by `event_synchronize` (host) or `event_wait` |
| ggml-sycl.cpp:8167-8202 comm exchange (#32058) | per-slot `read_done_by_q*` markers, `e_d2h_*`, returned `e_h2d_*` | D2H waited on the host (the device-side form leaks L0 events, per the code comment and level-zero#556); markers used as reuse guards |
| b50link.cpp:343 `d2h/h2d[2]` | native D2H events kept alive for the relay | intentional (the relay waits device-side) |
| fattn-mkl.cpp:592, 621 `ext_oneapi_get_last_event()` | dependency for the MKL call | yes |

No kept event is left unwaited. The research question ("events kept but never waited on") has a clean answer:
there are none on the hot path.

### 1.3 Latent defect: `event_wait` blocks the host
`ggml_backend_sycl_event_wait` (ggml-sycl.cpp:7346-7351) calls `sycl_event->wait()`. The scheduler means
"make this backend's queue wait" (CUDA: `cudaStreamWaitEvent`). The correct SYCL form is
`stream->ext_oneapi_submit_barrier({*ev})`. The scheduler only calls it when `sched->n_copies > 1`
(ggml-backend.cpp:2160, 2387), that is with pipeline parallelism. llama-context.cpp:686-692 turns that off for
`-sm tensor` (27B) and for any tensor override (Flash-Next's `--n-cpu-moe`). **No effect today.** It matters only if
someone runs a layer split with no overrides. Not fixed here (out of scope; one line, C++ scope).

### 1.4 Dropped events on every launch
485 `parallel_for`/`submit` sites, all on in-order queues, each returning a `sycl::event` that is dropped at once.
None uses `sycl_ex::nd_launch`/`sycl_ex::submit` (the enqueue free functions, which return no event; intel/llvm
#20309). VTune 0504 (Flash-Next decode, 64 tokens) puts `zeCommandListAppendLaunchKernelWithArguments` at 0.437 s over
128,530 calls: 3.4 µs per launch in L0 alone, about 2,000 launches and ~6.8 ms of host-thread time per token. That
overlaps GPU work when the GPU is behind. Step 021 (graph replay, 27B) gained nothing, but it ran while the
allreduce host wait was 87 % of the pass. That is no longer true with `B50LINK=2`, so 021 no longer bounds this.
The launch benchmark in job 0543 (`research/r2-audits/launchbench.cpp`) measures host µs per launch on the frozen
runtime for dropped event vs `nd_launch` vs kept event. Decision rule: if `nd_launch` saves < 1 µs per launch
(< 2 ms per token at most, before overlap), drop research-2 #2. If it saves more, the fix is one launch helper in
`common.hpp` used by the hot decode kernels (mmvq, dmmv/bf16, norm, binbcast, rope, getrows), behind an env switch,
C++ scope, lead's OK first.

## 2. (b) Copy-only command queue group

Existing evidence, before the probe:
- b50-link trace `agents/b50-link-runs/s1/d01a-27b-mtp-n2.trace/b50link-1-summary.json`: devices 0000:04:00.0 and
  0000:08:00.0, both `copy_only_ordinals: 2`. That is a bitmask, so ordinal 1 is copy-only (COPY flag, no COMPUTE)
  (hook.rs:236-268).
- SSD tier logs: `event=b50link_ring ... copy_ordinal=1` on both devices (sycl-tier.cpp:503-515 picks the first
  copy-only group). The ring has run on it with correct output (+10 % tg@4K, b50-link README).
- Same trace, `lists`: SYCL/UR created only `{ordinal 0, immediate, async}` lists on both cards. In that run every SYCL
  H2D/D2H copy, about 800k of them, went through the compute engine's list.

New probe: `rust/b50-link/src/bin/b50-qgroups.rs` (query only: zeInit, zeDriverGet, zeDeviceGet, device and PCI
properties, `zeDeviceGetCommandQueueGroupProperties`; no context, no allocation, no submit). It prints every group's
ordinal, flags, `num_queues` and fill-pattern size, as JSON. 3 unit tests (`cargo test --bin b50-qgroups`). Run in job
0042-0543 inside the frozen image (its `libze_loader.so.1` 1.32). Result in §5.

**Design consequence for r1 item 10:** the B50 has a blitter group, but SYCL does not use it for our copies. Overlapping
the expert upload with compute therefore needs a direct L0 immediate list on ordinal 1, which b50-link's `Ring`
already provides (`b50l_ring_new(..., copy_ordinal)`). It does not need a second SYCL queue or UR env tuning.
`UR_L0_USE_COPY_ENGINE` and friends could be tried as one more column in r1 item 2's L0 env matrix, but our own ring
path does not depend on them.

## 3. (c) Upstream `ggml/src/ggml-sycl` since our base

Base: upstream 459ab1cdd (2026-11-11 10:46) + #31873 + #32058 + #31428 = `b50-combo` 59945a57a (AE-PORTS.md:3).
Upstream fetched 2026-11-14 to 32bdc3a89 (90 commits). The SYCL-dir commits since the base:

| Commit | What | MUL_MAT_ID? | In our tree? |
|---|---|---|---|
| f3d7725a7 #32013 | `set_main_device` uses the cached device id | no | yes (ggml-sycl.cpp:6233) |
| dcbff2166 #31873 | AOT > 4 GB | no | yes (merged branch) |
| 09338b85e #31138 | oneDNN FA cache thread-safe, memoize runtime failures | no | **no**. It only matters with several server threads hitting the FA cache at once; worth taking at the next rebase. |
| 29dbbad2b #29801 | prune (removes 62 lines of dead ops) | no | no (no effect) |
| 31953bcf7 #32135 | `supports_op` RMS_NORM F32 only (BF16 added to CPU/CUDA) | no | no. Rebase note: without it, a BF16 RMS_NORM would claim SYCL support it lacks. No model of ours makes one. |

Open SYCL PRs touching MUL_MAT_ID: #31998 IQ4_NL/IQ4_XS reorder (ported, branch `iq4reorder` caa0608, ABAB 0539
queued), #31428 grouped XMX GEMM (merged into combo at 88c17f153; the PR head eec5c09ce adds only a no-XMX build
guard, nothing for us), #31871 F8 E4M3 MUL_MAT_ID (not our format; backlog note from 0515 stands: return false in
`supports_op` for F8 until it lands). Also relevant to plan item 8 (not SYCL): 3bce8bd50 #32100 "ggml-backend: prefetch
only inputs computed by earlier splits" is in our tree already (ggml-backend.cpp:2186).

## 4. (d) Spills and sub-group sizes of the AOT kernels

Method: the frozen `libggml-sycl.so` carries 225 zebins (`__CLANG_OFFLOAD_BUNDLE__sycl-spir64_gen`, e_machine 205).
I parsed each zebin's `.ze_info` (`execution_env.simd_size/grf_count/spill_size`, `per_thread_memory_buffers` with
usage `spill_fill_space`), 7,409 kernels in all. Then I joined that with VTune 0504's `tasks.csv`, which has SIMD
width, spill size and GRF per *executed* kernel for the Flash-Next decode. Scripts: `research/r2-audits/zeinfo_table.py`
and `extract_zeinfo.py`. No GPU.

### 4.1 Whole binary
- SIMD width: 16 (5,118), 32 (1,897), ESIMD/`simd 1` (394). **No SIMD 8 kernel at all.** The "picked sub-group 8 under
  register pressure" case from research-2 #4 does not occur.
- GRF: 128 for 6,542 kernels, 256 (auto large-GRF from `-ze-opt-enable-auto-large-GRF-mode`) for 867.
- Spill > 0: 102 kernels, all at 256 GRF. Stack calls: none.

### 4.2 Hot kernels
- Flash-Next decode (VTune 0504): **all 188 executed kernels spill 0** (the top 30 are 78 % of GPU task time). The BF16 DMMV
  (6 of the top 30, the top 3 included), IQ4_XS/IQ4_NL mmvq, MoE mmvq (iq4_nl, iq3_xxs), q6_K/q5_K ESIMD reorder DMMV, topk_moe, GDN and
  flash_attn_tile<256,256,1,4> run SIMD 16/32 (or ESIMD) at 128 GRF, except FA at 256 with no spill.
- 27B decode set (IQ4_NL ncols, IQ4_XS fused, Q4_K/Q5_K reorder, GDN, `flash_attn_tile<256,256,…>`): zebin table shows
  no spill for the mmvq/dmmv/GDN families. Among the D=256 FA tiles, `<256,256,2,1>` spills 384-704 B. The variant
  Flash-Next decode runs (`<256,256,1,4>`) spills nothing.

### 4.3 Where it does spill: the joint_matrix dequant GEMMs (prefill)
`fused_dequant_gemm_launch` and `grouped_dequant_gemm_launch` (fused-gemm.cpp), `fg_combo<half,half,32,64,{16,32},16>`,
every quant type: **spill 24.6-26.1 KB per thread, 32 KB scratch buffer, 256 GRF**. They run in two cases:
1. Dense MUL_MAT with 9..64 columns (`GGML_SYCL_FG_MAX_N` 64): short prompts and ubatch tails. Below 9 columns mmvq
   runs. At 1,024 rows oneDNN or the ESIMD `xmx_mul_mat` runs.
2. MUL_MAT_ID grouped GEMM for types the ESIMD grouped kernel (#31428, `GGML_SYCL_MMID_ESIMD` default 1) does not
   cover. `fused-gemm-esimd.hpp:13-22` covers q8_0, iq4_nl, iq4_xs, iq3_s, iq3_xxs and q2_K..q6_K, and **not iq2_xxs,
   iq2_xs, iq2_s or iq1_***.

Flash-Next IQ3_XXS expert types (GGUF header read of shard 1, 48 MoE layers): up/gate IQ2_XXS on 9 layers, IQ2_XS on
10, IQ2_S on 10, IQ3_S on 13, IQ3_XXS on 6. Down: Q2_0 on 30 layers, IQ4_NL on 18. So **29 of 48 layers' gate/up
expert GEMMs in prefill go to the spilling joint_matrix kernel**. Prefill offloads the CPU experts to the GPU, so all
48 layers count, not only the 6 GPU-resident ones. Q2_0 is not a fused-gemm type and takes the per-expert path.
r1 opus-3 put most of Flash-Next prefill in the per-ubatch expert upload, so the compute share of these kernels is
unknown until r1 item 2's Flash-Next prefill profile exists.

**Env-only A/B, no code (for r1-flagsweep-fn):** `GGML_SYCL_XMX_GATHER_TYPES=32655` (= `0x7FFF & ~0x70`: everything
except IQ2_XXS/IQ2_XS/IQ2_S) sends those layers to the per-expert library GEMM loop. Flash-Next prefill @4K and @32K,
C1 ABAB vs default. Output changes in summation order only (not bit-identical; A/A floor gate). If the profile shows
the IQ2_* joint_matrix GEMM is a large share and the env A/B loses, the proper fix is IQ2_* support in the ESIMD
grouped kernel. That is a kernel extension (C++ scope), and it should be proposed upstream to #31428's author first.

Minor: D=512 `flash_attn_ext_vec`/`flash_attn_tile` instances spill 0.3-3.8 KB (Gemma-4-class head size, not in the
current lineup). `ggml_mul_mat_q3_K_q8_1` (MMQ) spills 3.8-4 KB but is not on our paths (oneDNN/ESIMD take prefill).

## 5. GPU results (job 0042-0543, 14:16Z, 15 s, load 4.4-5.2, frozen image 51da580-live)

**b50-qgroups** (`state/tmp/r2-audits/qgroups.json`), identical on both cards (0000:04:00.0, 0000:08:00.0):

| Ordinal | Flags | Queues | Note |
|---|---|---|---|
| 0 | compute + copy + cooperative_kernels | 1 | the one CCS queue SYCL uses |
| 1 | **copy only** | **1** | one blitter (main BCS); no further link-copy groups are exposed |

So there is exactly one independent copy queue per card. r1 item 10 can rely on one in-order copy list per
device (as b50-link's ring already uses), not on several parallel blitters.

**launchbench** (`state/tmp/r2-audits/launchbench-v2-default.jsonl`), 20,000 tiny launches per mode, 2 reps. Without
a device selector the runtime lists each card twice. Devices 0/1 are the Level Zero entries (the backend ggml-sycl
uses); devices 2/3 are the second backend's view of the same cards (slower in every mode). This is inferred from the
order and the timings, since the benchmark did not print the backend.

| Device | parallel_for, event dropped (today) | nd_launch, no event | parallel_for, events kept |
|---|---|---|---|
| 0 (L0) | 2.146 / 2.178 µs | 1.899 / 1.939 µs | 3.209 / 2.180 µs |
| 1 (L0) | 2.078 / 2.073 µs | 1.844 / 1.836 µs | 2.980 / 2.110 µs |
| 2, 3 | 4.04-4.25 µs | 2.73-2.79 µs | 3.51-3.72 µs |

Host submit time equals wall time (the GPU keeps up with a tiny kernel), so these are pure host cost per launch.
**On Level Zero, launching without an event saves 0.23-0.25 µs per launch (~11 %).** At about 2,000 launches per
Flash-Next token, that is at most ~0.5 ms per token (~0.6 %) before overlap with GPU work, which is below ABAB noise.
Keeping events costs about 1 µs on the first rep (pool growth), and nothing after it.

**Verdict (a): below the 1 µs decision rule, so research-2 #2 is dropped.** Do not refactor the 485 launch sites.
The 3.4 µs per launch that VTune shows in `zeCommandListAppendLaunchKernelWithArguments` for real kernels is argument
and setup cost, not event cost.

## 6. Hand-offs
- r1-flagsweep-27b (via b50-lead): 27B prefill `-ub 2048 -b 2048` cell (plan item 12, not run here).
- r1-flagsweep-fn (via b50-lead): `GGML_SYCL_XMX_GATHER_TYPES=32655` prefill A/B (§4.3).
- r1 item 10 owner: copy-only ordinal 1 exists, and SYCL does not use it, so overlap goes through the b50-link ring (§2).
- Next rebase: take 09338b85e (#31138) and 31953bcf7's `supports_op` line (§3).
