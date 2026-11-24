# LONG-HORIZON RESEARCH COUNCIL — Engine-Level Report (Gemini 4 Neon)

**Date**: 2026-11-24  
**Scope**: Read-only engine-level analysis of (A) Qwen3.8 Flash-Next `GSQ-RCO-IQ3_XXS` decode path from `25.28 tok/s` (`124.62 ms/pass`) toward `50 tok/s` on `2x Intel Arc Pro B50 16 GiB + Core Ultra 9 285HX (8P+16E, 64 GiB DDR5)` with native `262,144` unquantised `f16` KV, and (B) Qwen3.8-27B `UD-Q4_K_XL` `194,560`-token `f16` Split-KV decode (`6.49 tok/s`, `323.38 ms/pass`).  
**Sources audited**: `RESULT-neon.md` (Exp 10-26d), `RESUME-NEON.md`, `IDEAS-MATRIX.md`, `RESULT-weights.md`, `CODE-READ/{00-TOP5-*,arcint.md,strata-hotrod.md,XeStrata.md,ninfer.md}`, live server logs (`21i`, `25j`, `25k`, `25u`, `26a`, `26c`, `26d`), and fork `speed-ideas-5` (`~/noevia-work/wt/speed-ideas-5/engine/llama` @ `1103f94d` + uncommitted `DECODE_FRAC`/`FAST_DECODE` diffs).

---

## Executive Verdict

1. **Exact engine ceiling on 2x B50 16 GiB (Flash-Next `IQ3_XXS`, 262K `f16` KV, 49K prompt)**: **`~40-45 tok/s` (`~80-90 ms/pass` at 3.59 tok/pass)**. Reaching **`50+ tok/s` (`<= 71.8 ms/pass`)** on 2x B50 requires **either** (a) opt-in lossy weight changes (`BF16 hc_* -> Q8_0` load-time repack + smaller expert quant `IQ2_XS/IQ2_XXS`, pushing to **`~47-53 tok/s`**), **or** (b) higher-VRAM/bandwidth hardware (**2x Arc Pro B60 24 GiB** or **2x B70 32 GiB**, which doubles memory bandwidth and fits 75-100% of `IQ3_XXS` experts on-card for **`55-70+ tok/s`** exact).
2. **All-on-GPU is mathematically impossible on 2x B50 16 GiB with 262K `f16` KV**: fixed non-expert VRAM is **`17.11 GiB`** (`17,516 MiB`), leaving only **`13.17 GiB`** usable for `120.80 B` routed expert parameters. Even `IQ1_M` (`1.75 bpw`) requires **`24.6 GiB`** for experts (`41.7 GiB` total), exceeding 32 GiB by `11.4 GiB`.
3. **Why Flash-Next is at 124.6 ms/pass today**: after `OMP_WAIT_POLICY=active` + `-t 8` (`25i`/`25j`), the bottleneck flipped from CPU wake latency to **serial `gpu_wait` (`70.2 ms`, 60.5%) + `cpu` (`22.0 ms`, 19.0%) + `launch` (`18.5 ms`, 15.9%)** across 49 scheduler CPU splits (`99.27%` of layer-lookups have a CPU miss). The `25u/25v` U-curve (`115.08 ms/pass` at 23.3% GPU / 76.7% CPU) proves GPU MoE is currently slower per expert than CPU Maya AVX2 at decode batch `rows=5`, and GPU/CPU do not overlap.
4. **27B 194K `f16` Split-KV (`6.49 tok/s`, `323.38 ms/pass`)**: `26c` (`timing-27b-f16-prof194k-prof152k-194k/server.log`) proves **`162.5-163.5 ms` (66.5% of pass)** is CPU `FLASH_ATTN_EXT` running at only **`15.1 GB/s`** (`10.04 ms/layer` x 16 layers for `152 MiB/layer` cold KV). Direct AVX2+F16C fused GQA (`GGML_CPU_FA_F16_FAST_DECODE`, `26f`) + dynamic P/E work-stealing + GPU||CPU overlap projects **`~15-19 tok/s` (`~115-145 ms/pass`, 2.3-2.9x)**, 100% exact.

---

## 1. Exact Per-Op / Per-Layer Breakdown of the 124.62 ms/pass Champion

### 1.1 Measured Champion (`25j` `t8-adapt0`) and Timeline (`25k` `t8-tl3`)
From `RESULT-neon.md` (`25j`, `25k`, lines 758-776) and `timing-fn-f16-t12-t8-tl3/server.log`:
- **Champion (`25j`, `TIMELINE=0`, 49,152 prompt, 262K `f16` KV)**: `25.28 tok/s` = **`124.62 ms/pass`**, `3.59 tok/pass` (`acc=44/54`, `81.5%`, per-pos `(0.889, 0.722, 0.500, 0.333)`), draft **`14.84 ms/pass`** (`252.2 ms / 17`), prefill `185.03 tok/s`, `GPU0 = 14,725 MiB`.
- **Instrumented verify pass (`25k` `t8-tl3`, `rows=5`, `TIMELINE=3` adds ~5 ms sync tax -> `129.62 ms/pass` total, `116.1 ms` verify wall)**:

| Component | Time (ms/pass) | Share of verify (`116.1 ms`) | Per-layer avg (48 layers) | Source / Notes |
|---|---:|---:|---:|---|
| **`gpu_wait`** (GPU MoE hits + dense `hc_*`/GDN/QSA/FA/indexer) | **`70.2 ms`** | **60.5%** | `1.46 ms` | `25k` `t8-tl3`; `63.2%` of routes on GPU (`~31.6/50` pairs/layer) |
| **`cpu`** (48 CPU MoE-miss splits + lazy PLE `GET_ROWS`) | **`22.0 ms`** | **19.0%** | `0.46 ms` | `25k` `t8-tl3`; `99.27%` of lookups (`952/959`) hit CPU path |
| **`launch`** (SYCL/L0 submit + 98 split transitions) | **`18.5 ms`** | **15.9%** | `0.39 ms` | `25k` `t8-tl3`; broken into ~98 splits by CPU MoE |
| **`tail_wait`** | `2.9 ms` | 2.5% | `0.06 ms` | `25k` `t8-tl3` |
| **`upload`** (`ADAPT_SWAPS=0`, slot map only) | `0.96 ms` | 0.8% | `0.02 ms` | `98 KB/pass` (down from `31.26 MB` before `ADAPT_SWAPS=0`) |
| **`d2d` + `pf_issue` + `h2d`** | `1.33 ms` | 1.1% | `0.03 ms` | `0.74 + 0.39 + 0.20 ms` (`-sm layer` = 1 card hop/pass) |
| **MTP Draft (`SYCL1`, `mtp98k`, `n_max=4`)** | **`14.84 ms`** | *(outside verify)* | — | `25j`: `252.2 ms / 17`; `25k`: `2.39 ms/step` + `104.9 ms` 1x `rows=2` realloc stall |

### 1.2 CPU Per-Op Breakdown (`21i` `GGML_CPU_OP_PROF=192`, `omp-active`)
From `ladder-speed5-fn262k-q/timing-fn262k-q-prof-omp-active/server.log` (per CPU split, ~49 splits/pass, `-t 4`):
- `graph_us = 206.9-248.3 us/graph` (down from `791.8-1,889.5 us` before `OMP_WAIT_POLICY=active`):
  - **`MUL_MAT_ID`**: `129.6-203.6 us/graph` (`n=2.62-2.75`, **~70%** of CPU split = `~15.5 ms/pass`)
  - **`GET_ROWS`** (lazy `per_layer_token_embd` + `cpu_map`): `37.2-67.6 us/graph` (`n=1.02`, **~25%** = `~5.5 ms/pass`)
  - **`GLU`**: `2.8-2.9 us/graph` (`n=0.88-0.92`, **~1.3%** = `~0.3 ms/pass`)
  - **`first_node_us`** (OMP wake): `2.2-4.4 us/graph` (was `57.4-233.1 us` without `OMP_WAIT_POLICY=active`).

### 1.3 What the Profiler Currently Lacks (What to Add)
Neither `GGML_SCHED_TIMELINE` nor `GGML_CPU_OP_PROF` breaks down **SYCL GPU ops** or **per-quant-type time** (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `Q2_0`, `BF16` `hc_*`):
- **Add `GGML_SYCL_OP_PROF=1`** in `ggml/src/ggml-sycl/ggml-sycl.cpp`: enable `sycl::property::queue::enable_profiling` when set, aggregate `event.get_profiling_info<command_end>() - command_start()` by `(ggml_op, src[0]->type)` and print once per decode pass. This splits the `70.2 ms` `gpu_wait` into exact GPU MoE by quant vs BF16 `hc_*` (`1.20 GiB/tok`) vs GDN/QSA/FA/indexer.
- **Extend `GGML_CPU_OP_PROF`** in `ggml/src/ggml-cpu/ggml-cpu.c` to key by `(op, src[0]->type)` so CPU `MUL_MAT_ID` time is attributed per expert quant (`IQ2/IQ3` vs `IQ4_NL/Q2_0`).

### 1.4 Diagnosis of `26a`/`26d` (`DECODE_FRAC=0.25` Regression: `337-362 ms/pass`)
In `25u` (`cache2800`), 23.3% GPU / 76.7% CPU achieved **`115.08 ms/pass`** (`-9.54 ms` vs `25j`). Yet `26a` (`df025`, `9.35 tg = 337.05 ms/pass`) and `26d` (`df025` with `l.slot_map_cpu`, `7.56 tg = 362.14 ms/pass`) regressed by `+212-237 ms/pass` despite identical `25.4%` GPU hit rate (`timing-fn-f16-26a-df025-df025/server.log`, `src/llama-moe-cache.cpp:1330-1370`):
- `l.slot_map_cpu` is allocated in `ctx_host` (`ggml_backend_cpu_buffer_type()` — **NOT** SYCL pinned USM, despite the comment at `llama-moe-cache.cpp:1356`), AND `26a`/`26d` ran with `TIMELINE=0`, hiding whether `h2d`, `cpu`, or `gpu_wait` spiked (in `26d`, cache seeding itself jumped `1.34s -> 5.39s`, indicating host/driver stall).
- **Action**: run a single 1-arm `TIMELINE=3` diagnostic on `df025` (abort after 3 decode passes) to isolate the exact `+215 ms` bucket before fixing.

---

## 2. Ranked Engine & Kernel Changes (Flash-Next Decode, 49K+ `f16` KV)

| Rank | Change | Code Location | Exact? | Expected `ms/pass` Saved | Effort | Notes / Dependencies |
|---:|---|---|---|---:|---|---|
| **1** | **In-graph SYCL doorbell + fused per-layer CPU miss tier** (`arcint` M1 / `HotRod` H1 / `XeStrata` X1+X2): GPU `kernel_miss_publish` + `kernel_miss_wait` (`L1UC_L3UC` uncached hints), CAS-word spin pool, pair-grouped 1x activation quant + gate/up (`RB=32`) + SwiGLU + down (`RD=128`) using existing `GGML_CPU_MMID_MAYA` `rows_mr`. Overlaps `22 ms` CPU cold MoE behind GPU hot MoE & removes all 48 scheduler CPU splits. | `src/llama-graph.cpp:2577,2872`, `src/llama-moe-cache.cpp:1285-1430`, new `ggml/src/ggml-sycl/miss-cpu.cpp`, `ggml/src/ggml-cpu/ggml-cpu.c:1505` | **Exact** | **`-28 to -42 ms`** (`124.6 -> ~83-97 ms`) | L | Biggest single lever. Eliminates ~12-15 ms split/launch tax + hides ~16-22 ms CPU behind GPU + enables Rank 3. |
| **2** | **Fix & tune dynamic GPU||CPU decode balance (`DECODE_FRAC ~0.25-0.35`)**: keep `11.2 GiB` cache for `185+ pp` prefill, shift decode experts to ~25-35% GPU / 65-75% CPU (matching `25u` `cache2800` `115.08 ms/pass`). | `src/llama-moe-cache.cpp:1330-1370` | **Exact** | **`-9.5 to -12 ms`** *(subsumed by Rank 1)* | S | Immediate pre-doorbell win. `25u` already proved `-9.54 ms/pass` (`124.6 -> 115.1 ms`). |
| **3** | **SYCL Graphs / Level Zero command-list capture** (`GGML_SYCL_ENABLE_GRAPH=1` / `ext_oneapi_limited_graph`): capture each card's 24-layer decode window as a single persistent graph. | `ggml/src/ggml-sycl/ggml-sycl.cpp:117,488,724` | **Exact** | **`-6 to -12 ms`** (`launch 18.5 -> ~6-8 ms`) | M | **Blocked today** by 48 CPU splits; unlocked immediately once Rank 1 removes scheduler splits. |
| **4** | **Load-time `BF16 -> Q8_0` repack of `hc_*` hyper-connections** (`1.20 GiB/tok -> 0.64 GiB/tok`; `0.61-0.70%` rel. RMSE per `RESULT-weights.md` §3 / `bf16_requant.json`). | `src/llama-model.cpp` (load repack), `ggml/src/ggml-sycl/mmvq.cpp` | **LOSSY (opt-in flag)** | **`-5 to -9 ms`** | M | `hc_*` is **27% of all decode weight bytes** (`1.20 / 4.4 GiB`). Requires 48K KL/perplexity gate. |
| **5** | **MTP commit/draft overlap (`HotRod` H3) + OS latency tuning (`strata-perf-setup` P3) + fix `rows=2` realloc stall** (`104.9 ms` 1x stall in `25k`). | `common/speculative.cpp`, `src/llama-context.cpp`, MS02 OS (`cpupower`/C3/EPP/ASPM) | **Exact** | **`-4 to -10 ms`** (`-2..-4` H3, `-2..-6` OS) | S | Fixed `n_max=4, p_min=0.5` already beat `n_max=3/5`, `p_min=0.4/0.6` (`25d3`, `25r`). Wider verify trees hurt MoE due to extra unique experts. |
| **6** | **CPU AVX-VNNI (`vpdpbusd`) inside `GGML_CPU_MMID_MAYA` `rows_mr` kernels** (285HX has `AVX_VNNI=1` confirmed in `26a` log). | `ggml/src/ggml-cpu/ggml-cpu.c:1505` + Maya `rows_mr` headers | **Exact** | **`-2 to -5 ms`** (`-4..-6` at 75% CPU share) | M | Replaces `vpmaddubsw+vpmaddwd+vpaddd` with `vpdpbusd` in the 7 expert quant inner loops. |
| **7** | **Expert quant kernel switch (`Q2_K` / `Q4_0` vs `IQ2/IQ3` on Xe2)**: see §2.1 below. | `ggml/src/ggml-sycl/vecdotq.hpp:176-1962`, `mmvq.cpp:3017-3182` | **LOSSY (new GGUF)** | **`-3 to -6 ms`** (`Q2_K` only; `Q4_0` **slower**) | L | Cannot improve inside the same GGUF; `Q4_0` is +50-80% larger -> worse bandwidth & cache. |
| **8** | **Exact router lookahead prefetch** (`HotRod`/`Strata` `l -> l+1` async upload). | `src/llama-moe-cache.cpp`, `src/llama-graph.cpp` | **Exact** | **`0 to -2 ms`** (**DEFER**) | L | `25t` (`63.6% -> 78.8%` hit) **slowed** decode (`124.6 -> 134.6 ms`); `HotRod` H6 found lead time limits. Revisit only after Rank 1. |
| **9** | **Expert-Parallel (EP) across 2x B50** (split 10 active experts/layer across GPU0+GPU1). | `ggml-backend-meta.cpp` / `llama-graph.cpp` | **Exact** | **`+10 to +25 ms` (SLOWER — DROP)** | XL | Adds 96 cross-GPU PCIe Gen4 x4 host-staged syncs/pass vs `0.74 ms` (`1` hop) in `-sm layer`. Matches `arcint` M5 drop. |

### 2.1 Why `23% GPU / 77% CPU` Won the U-Curve (`25u`/`25v`)
- `25t/25j/25u/25v` measured a clean U-curve at 49K: `79% GPU (15.6 GiB) = 134.61 ms` -> `64% GPU (11.2 GiB) = 124.62 ms` -> `49% GPU (7.0 GiB) = 123.81 ms` -> **`23% GPU (2.8 GiB) = 115.08 ms`** -> `0% GPU = 132.67 ms`.
- At `rows=5`, Flash-Next activates `~35-42` unique experts/layer (`n_embd=2560, n_ff_exp=640`, small `nrows=640`). On B50 (16 Xe2 cores, ~224 GB/s), `MMVQ` across scattered 1.75 MB experts suffers low occupancy + LUT overhead (`gpu_wait = 70.2 ms` vs `cpu = 22.0 ms`). On 285HX (8 P-cores, 36 MB L3, ~65 GB/s DDR5, `GGML_CPU_MMID_MAYA` + `OMP_WAIT_POLICY=active`), shifting 40% of routes to CPU cuts `gpu_wait` faster than `cpu` grows. Once Rank 1 overlaps GPU and CPU, the optimal split shifts to `~35-45%` GPU where `T_gpu_moe(f) ~= T_cpu_moe(1-f)`.

### 2.2 IQ vs K-Quant / Q4_0 Kernel Costs on Xe2 (`vecdotq.hpp` / `mmvq.cpp`)
- Code audit of `ggml/src/ggml-sycl/vecdotq.hpp:1541-1962` and `mmvq.cpp:3071-3182`: all 7 Flash-Next expert quants (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `Q2_0`) **already use `dpct::dp4a`**, and `IQ2/IQ3` already load codebooks into Xe2 SLM (`IQ_SLM=1`, which delivered `-32.95 ms/pass` in `25c`).
- `Q4_0` (`vecdotq.hpp:414,902`, supports `GGML_SYCL_MOE_Q4_0_REORDER`) and `Q4_K`/`Q2_K` (`vecdotq.hpp:176,249`) avoid LUT index extraction (`~1.25-1.5x` faster ALU/weight), **but** `Q4_0` (`4.5 bpw`) is `1.58x` larger than `IQ3_XXS` (`2.85 bpw` effective), increasing VRAM/DDR5 traffic and cutting cache slots by 37% -> **net slower**. `Q2_K` (`~2.6-3.0 bpw`, zero LUT, pure `dp4a`) is the only K-quant that could beat `IQ3_XXS` per byte, but requires a new GGUF and loses quality vs imatrix `IQ3_XXS`. Fused XMX dequant GEMM for IQ experts was already measured **4-5x slower** (`strata-hotrod.md` H6, matching our dropped `r5-k`).

---

## 3. Does 50 tok/s Need Everything on GPU? Exact File-Size & VRAM Arithmetic

### 3.1 Fixed Non-Expert VRAM on 2x Arc Pro B50 (`32.00 GiB` nominal / `30.27 GiB` safe cap @ `15,500 MiB/card`)
Measured directly from `timing-fn-f16-t12-t8-tl3/server.log` (262,144 native `f16` KV):

| Allocation | SYCL0 (MiB) | SYCL1 (MiB) | Total (MiB) | Total (GiB) |
|---|---:|---:|---:|---:|
| Dense main model weights (`hc_*`, attn/GDN, shared exp, output) | `1,659.87` | `2,004.77` | `3,664.64` | `3.58 GiB` |
| Main model `f16` KV cache (262,144 ctx: K/V + QSA indexer) | `3,840.00` | `3,840.00` | `7,680.00` | `7.50 GiB` |
| Main model recurrent GDN state (`RS`) | `297.89` | `264.96` | `562.85` | `0.55 GiB` |
| Main model compute buffers (`-b 2048 -ub 1024`) | `1,241.23` | `1,113.75` | `2,354.98` | `2.30 GiB` |
| MTP draft (`Q4_K_M` weights `2,305.68` + `f16` KV `640` + compute `228.28` + `h_nextn` `80.04`) | `0.00` | `3,254.00` | `3,254.00` | `3.18 GiB` |
| **Total Fixed Non-Expert VRAM** | **`7,038.99`** | **`10,477.48`** | **`17,516.47`** | **`17.11 GiB`** |
| **Remaining VRAM for Routed Experts** (`31,000 MiB` cap) | `8,461` | `5,023` | **`13,484`** | **`13.17 GiB`** |

### 3.2 Flash-Next File-Size Arithmetic (`176.94 B` total params; `120.80 B` routed expert params)
From `25k` log + `RESULT-weights.md`: `per_layer_token_embd` = `27,465 MiB` (`26.82 GiB`, lazy RAM/NVMe gather, 0 VRAM), dense = `3.58 GiB`, routed experts = `48 x 512 x 3 x 2560 x 640 = 120.80 B` params:

| Variant | Expert BPW | Expert Size (GiB) | Total GGUF (GiB) | Total VRAM Needed (GiB) | Deficit vs `30.27 GiB` Cap | Fits 2x B50? |
|---|---:|---:|---:|---:|---:|---|
| **Current `GSQ-RCO-IQ3_XXS`** | `2.85` | **`39.97 GiB`** | **`70.62 GiB`** | `57.08 GiB` | **`-26.81 GiB`** | **NO** (27% resident) |
| **`IQ2_XS`** | `2.31` | **`32.5 GiB`** | `~62.9 GiB` | `49.6 GiB` | **`-19.3 GiB`** | **NO** (41% resident) |
| **`IQ2_XXS`** | `2.06` | **`29.0 GiB`** | `~59.4 GiB` | `46.1 GiB` | **`-15.8 GiB`** | **NO** (45% resident) |
| **`IQ1_M`** | `1.75` | **`24.6 GiB`** | `~55.0 GiB` | `41.7 GiB` | **`-11.4 GiB`** | **NO** (54% resident) |

*(Even reducing KV from 262K to 49K only frees `6.0 GiB` -> `19.2 GiB` for experts, STILL short of `IQ1_M` by `5.4 GiB`. All-resident `IQ3_XXS` requires **>= 64 GiB VRAM** [2x B70 32 GiB], or **48 GiB VRAM** [2x B60 24 GiB] for `IQ2_XXS`/`IQ1_M` — which is why Strata-HotRod hits `55-72 tok/s` on 2x B60 24 GiB.)*

### 3.3 Path to 50 tok/s (`<= 71.8 ms/pass` at `3.59 tok/pass`)
- **2x B50 16 GiB (EXACT, current `IQ3_XXS` + 262K `f16` KV)**:
  - `124.6 ms` -> `-34 ms` (Rank 1 Doorbell + fused CPU + overlap) -> `-9 ms` (Rank 3 SYCL Graphs) -> `-5 ms` (Rank 5 H3 + OS tuning) -> `-3 ms` (Rank 6 AVX-VNNI) = **`~74-85 ms/pass` (`~42-48 tok/s` optimistic, `~40-45 tok/s` realistic)**.
- **2x B50 16 GiB (OPT-IN LOSSY)**: add Rank 4 (`BF16 hc_* -> Q8_0`, `-6..-9 ms`) + `IQ2_XS/IQ2_XXS` (`-5..-8 ms` bandwidth) -> **`~62-72 ms/pass` (`~50-58 tok/s`)**, non-exact.
- **Hardware upgrade (EXACT, `IQ3_XXS` + 262K `f16` KV)**: **2x Arc Pro B60 24 GiB** (~2x memory bandwidth, 48 GiB VRAM -> ~78% of `IQ3_XXS` resident, or 100% of `IQ2_XXS`) or **2x B70 32 GiB** (100% of `IQ3_XXS` resident, zero CPU splits, SYCL graphs) -> **`55-70+ tok/s`**.

---

## 4. Qwen3.8-27B 194K `f16` Split-KV Decode Bottleneck (`6.49 tok/s`) & Exact Fix

### 4.1 Exact Profile from `26c` (`timing-27b-f16-prof194k-prof152k-194k/server.log`)
At `194,560` tokens (`HOT_CELLS=155,648` VRAM, `38,912` cold RAM = `152 MiB/layer` x 16 layers = `2.43 GiB` cold KV):
- `25q` (64 tok, `TIMELINE=0`): **`6.49 tok/s` (`323.38 ms/pass`, `acc=34/57`, mean len `2.17`, 64/64 exact)**.
- `26c` (`rows=3` verify pass, `TIMELINE=1 + OP_PROF=1`, `wall = 244.3-245.5 ms`):
  - **`cpu = 162.5-163.5 ms` (`66.5%`)**: 16 layers x **`10.04 ms/layer`** (`FLASH_ATTN_EXT: 9,968-10,112 us/graph` at `rows=3`; `8,324-8,392 us` at `rows=1`). Effective DDR5 bandwidth = `152 MiB / 10.04 ms` = **`15.1 GB/s`** (**~4x below** DDR5 peak `~60-65 GB/s`!).
  - **`gpu_wait = 36.2-39.0 ms` (`15.5%`)** | **`launch = 30.8 ms` (`12.6%`, 98 splits / 49 CPU splits)** | **`d2h = 6.0-6.5 ms`** | **`h2d = 3.6 ms`** | **`host_gap = 3.4 ms`**.
  - **MTP draft (`sched=1`, `rows=1`)**: `12.1 ms/step` (`cpu = 8.55 ms` for 1 cold-KV layer).

### 4.2 Exact Fix (3 Stages, 100% Exact `f16` KV)
1. **Direct AVX2+F16C+FMA fused GQA grouped F16 decode (`GGML_CPU_FA_F16_FAST_DECODE=1`, `ggml/src/ggml-cpu/ops.cpp:10280+`, staged in `26f`)**: eliminates F16->F32 KV tile scratch copy, reads each F16 K/V row once into YMM registers across all `G=6 x n_q=3 = 18` grouped queries -> pushes DDR5 bandwidth `15.1 -> 45-55 GB/s` (`10.04 -> ~2.8-3.4 ms/layer`, **saving `-105 to -115 ms/pass`**).
2. **Dynamic work-stealing across P+E cores** (replace static `chunk_size = nek1 / n_chunks` in `ops.cpp:10300`, which stalls 8 P-cores on 8/16 E-cores) -> **`-15 to -25 ms/pass`**.
3. **True async GPU hot-KV || CPU cold-KV overlap** (launch CPU cold-KV partial `(O_c, m_c, l_c)` asynchronously while GPU runs hot `fattn-dpas-f16` + FFN, eliminating serial `gpu_wait + cpu` and cutting split `launch` from `30.8 ms`) -> **`-30 to -45 ms/pass`**.
- **Projected 27B 194K decode**: `323.38 ms/pass (6.49 tok/s)` -> **`~115-145 ms/pass` (`~15-19 tok/s`, 2.3-2.9x)**, exact `f16` KV.

---

## 5. Staged Execution Plan with 49K Early-Abort Screens

Every step builds on N5 only, screens at `49,152` tokens (`194,560` for 27B), requires token-ID parity (for exact items), and aborts after 3 decode passes if the gate fails:

| Stage | Experiment | Target | Gate / Early-Abort Screen | Go / No-Go Threshold |
|---|---|---|---|---|
| **S0 (1 hr)** | **27B `26f` (`GGML_CPU_FA_F16_FAST_DECODE`) + FN `26a` `TIMELINE=3` diag + `GGML_SYCL_OP_PROF=1`** | Both | 27B: 194K 16-tok; FN: 49K 3-pass `TIMELINE=3` | 27B `< 200 ms/pass` (`>10 tg`); FN identifies exact `+215 ms` bucket & `70.2 ms` GPU breakdown |
| **S1 (0.5 day)** | **OS latency screen (`strata-perf-setup` P3) + `DECODE_FRAC` fix** | FN 49K | 49K, 64 tok, `TIMELINE=0`, parity vs `25j` | Keep if `<= 112 ms/pass` (`-10%` vs `124.6 ms`) and `pp >= 180` |
| **S2 (2-3 days)** | **SYCL Doorbell Stage A+B + Fused CPU Miss Tier (`miss-cpu.cpp`, `arcint` M1 / `HotRod` H1)** | FN 49K | Step 1: SYCL doorbell ping-pong microbench (abort if median `> 30 us`); Step 2: 1-layer unit test (abort if `> 0.7 ms`); Step 3: 49K screen | Keep if `<= 95 ms/pass` (`>= 35 tok/s` at 3.59 acc), 64/64 exact |
| **S3 (1-2 days)** | **SYCL Graphs (`GGML_SYCL_ENABLE_GRAPH=1`) on split-free FN + MTP commit/draft overlap (`HotRod` H3) + `rows=2` realloc fix** | FN 49K & 194K | 49K 3-pass early-abort + 194K depth check | Keep if `<= 82-88 ms/pass` (`>= 40-43 tok/s` exact) |
| **S4 (1-2 days)** | **CPU AVX-VNNI `vpdpbusd` in Maya `rows_mr` + 27B dynamic P/E chunking & GPU||CPU cold-KV overlap** | Both | Unit test bitwise-exact + 49K (FN) / 194K (27B) | FN `< 80 ms/pass` (`~45 tok/s` exact); 27B 194K `>= 15 tok/s` |
| **S5 (Opt-in)** | **Lossy gate: `BF16 hc_* -> Q8_0` load-time repack** (behind explicit opt-in flag) | FN 49K | 48K KL/perplexity check + 49K decode screen | Offer opt-in only if KL acceptable AND `>= -6 ms/pass` (pushes toward `~48-50 tok/s` on 2x B50) |
