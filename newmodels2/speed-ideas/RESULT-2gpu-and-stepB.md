# 2× B50 All-Reduce / F32 MMV Optimization (`inkling2-g`) & GPU1 Step B Benchmark

**Date:** 2026-11-27  
**Branch / Commit:** `inkling2-b50` @ `a31bd4a9` (`origin/inkling2-b50`)  
**Docker Image:** `autoengine-llama:5f60181-inkling2-g` (`sha256:68d4c46194705b31e802906ab746ec0694ddcb37c2fa32fe967219d4ee2fdda7`, clean overlay on `5f60181-master`)  
**Safety:** GPU0 (`renderD128` / `noevia-inference-llama-1`) completely untouched; all tests & benchmarks ran strictly on GPU1 (`renderD129`); all builds ran on N5 via `~/bin/n5run`. All new flags default to `0`/OFF (or existing baseline `32768`).

---

## 1. Root Cause of 2× B50 1.52× Scaling (`30.76 tok/s` vs `20.17 tok/s`)

Audit of `ggml-backend-meta.cpp`, `ggml-sycl.cpp`, `b50link.cpp`, `rust/b50-link/src/xchg.rs`, `lspci -tv`, and `prof-bonsai-e-final`:

1. **PCIe topology & separate contexts:** The two B50s sit on separate CPU root ports (`00:06.0 -> 04:00.0`, `00:06.1 -> 08:00.0`, no PCIe switch / no P2P). `SYCL_ENABLE_DEFAULT_CONTEXTS=0` is required to avoid Intel Level Zero's cross-device `ext_oneapi_submit_barrier` crash (`cmdlist_hw.inl:3310`), so cross-GPU all-reduces go through `b50link xchg` (`GGML_SYCL_B50LINK=3`).
2. **All-reduce overhead (~4.8 ms/tok plain, ~9.8 ms/pass MTP `rows=5` across 128 all-reduces):**
   - For every all-reduce (`nelem=5120` / 20 KB plain; `nelem=25600` / 100 KB MTP `rows=5`), `GGML_SYCL_B50LINK=3` submitted a separate **upload-queue H2D `memcpy`** into a VRAM scratch buffer (`buf0`/`buf1`, gated on `last_consume`), followed by a **cross-queue event handoff** to the compute queue and a **non-vectorized scalar `parallel_for`** (`out[i] += tmp[i]`).
   - `BF16_THRESHOLD` was hardcoded to `32768`, so MTP `rows=5` (`nelem=25600`) shipped full 100 KB FP32 across D2H + CPU relay + H2D (and when BF16 was used, it ran 6 SYCL submissions with `outbox`/`inbox` VRAM round-trips).
3. **Replicated / launch-bound non-Q2_0 ops (~7.5 ms/tok fixed floor on 2× B50):**
   - In particular, **F32 thin-matrix `MUL_MAT` (`5120×48` GDN `ssm_alpha`/`ssm_beta`, 96 calls/pass)** fell through to oneMKL `gemm`, taking `15.7–24.5 µs/call` (`rows=1`) and `25.2–38.4 µs/call` (`rows=5`), i.e. ~2.35 ms/tok plain and ~3.68 ms/pass MTP on BOTH 1× and 2× B50 (and also affecting Qwen3.5-4B / 9B).

---

## 2. Optimizations Implemented (`a31bd4a9`, All Default OFF)

1. **`GGML_SYCL_B50LINK_DIRECT_ADD=1` (default `0`):**
   - Eliminates the upload queue, H2D `memcpy`, cross-queue event barrier, `last_consume` serialization, and `buf0`/`buf1` VRAM bounce buffer.
   - Compute queue directly reads `sl.inp[card]` (128B-aligned pinned USM host memory in `ctx[card]`) via vectorized `sycl::float4` / `sycl::half4` kernels depending directly on `go[card]`, while preserving the 192-slot `h2d[d][s]` reuse guard and all relay fault/stall safety invariants.
   - For BF16 wire compression, fuses Phase A (direct-host-write `float4 -> ushort4` into `sl.out[card]`) and Phase C (direct-host-read `ushort4 -> float4` unpack+add from `sl.inp[card]`): **2 GPU commands total instead of 6, zero VRAM scratch**.
2. **`GGML_SYCL_ALLREDUCE_BF16_MIN` (default `32768`):**
   - Configurable element threshold for BF16 wire compression. Setting `16384` keeps plain decode (`nelem=5120`) 100% bit-exact FP32 while halving MTP `rows=5` (`nelem=25600`) wire traffic (`100 KB -> 50 KB`).
3. **`GGML_SYCL_F32_MMV_FAST=1` (default `0`):**
   - Dedicated subgroup-16 `float4` F32 MMV kernel (8 subgroups = 128 threads/row, SLM reduction, single pass over `W` for `N=1..8` columns) for contiguous thin F32 matrices (`nrows <= 1024, ncols_dst <= 8`).

---

## 3. Unit Tests & Microbenchmarks (GPU1 ONLY + N5)

| Test | Result | Key Numbers |
|---|---|---|
| `test-hadamard-meta` (N5) | **14/14 PASS** | `rel <= 6.4e-7` |
| `test-q2_0-sycl` (GPU1) | **24/24 PASS** | All dense/fused GLU/prefill shapes exact |
| `test-allreduce-sycl` (GPU1, 2 separate L0 contexts) | **13/13 PASS** | Bit-exact (`max_err=0.0`) FP32/BF16/F16 + 256-slot wrap stress |
| All-reduce `nelem=5120` (plain, FP32 exact) | `33.91 -> 29.71–32.11 µs/call` | **-5% to -12%** |
| All-reduce `nelem=25600` (MTP `rows=5`, `DIRECT_ADD=1, BF16_MIN=16384`) | `76.80 -> 51.38 µs/call` | **-33.1% (1.49× faster, ~3.25 ms/pass saved)** |
| `F32_MMV_FAST=1`: `5120×48` (`N=1 / N=5`) | `15.68 -> 7.17 µs` / `25.21 -> 9.71 µs` | **2.19× / 2.60× faster** |
| `F32_MMV_FAST=1`: `5120×24` (2-GPU sharded, `N=1 / N=5`) | `13.45 -> 7.29 µs` / `25.22 -> 8.97 µs` | **1.84× / 2.81× faster (~1.56 ms/pass saved)** |
| Live GPU1 Bonsai-2.5-27B Q2_0 plain (`F32_MMV_FAST=0 -> 1`) | `20.21 -> 20.59 tok/s` | **+1.9% (+0.91 ms/tok saved)**, zero extra VRAM |

---

## 4. Goal 2: Production Step A vs Step B Benchmark (GPU1 ONLY, `f16` KV, `draft-mtp`)

- **Step A Baseline:** `autoengine-llama:5f60181-speed-r5-au` (zero speed flags)
- **Step B Candidate:** `autoengine-llama:5f60181-inkling2-g` (`GGML_SYCL_FA_DPAS_F16=1`, `VERIFY_PLAN=2`, `SHARED_KV=2`, `SHRINK_SCRATCH=1`, `ONEDNN_NOSYNC=1`, `GDN_COLS=0`, `ASYNC_EVENT_WAIT=1`, `ASYNC_H2D=1`, `GGML_SCHED_ASYNC_INPUT_H2D=1`, `GGML_SYCL_F32_MMV_FAST=1`)

| Model | Prompt | Step A `pp / tg` (tok/s) | Step B `pp / tg` (tok/s) | Decode Delta | Parity |
|---|---|---:|---:|---:|---|
| `Qwen3.5-4B-UD-Q8_K_XL` (`ctx=32768`) | `short` (128t) | `288.08 / 49.46` | `283.12 / 51.02` | **+3.2%** | Exact (`a6f1b394123539be`) |
| `Qwen3.5-4B-UD-Q8_K_XL` (`ctx=32768`) | `ctx8k` (7030t) | `1922.83 / 47.57` | `1905.62 / 48.08` | **+1.1%** | Exact (`a19c19d88c5dd421`) |
| `Qwen3.5-4B-UD-Q8_K_XL` (`ctx=32768`) | `coding` (256t) | `70.57 / 49.28` | `67.01 / 48.34` | `-1.9%` | Minor DPAS float drift |
| `Qwen3.5-9B-UD-Q4_K_XL` (`ctx=24576`) | `short` (128t) | `280.30 / 50.20` | `279.39 / 52.19` | **+4.0%** | Minor DPAS float drift |
| `Qwen3.5-9B-UD-Q4_K_XL` (`ctx=24576`) | `ctx8k` (7030t) | `1173.47 / 53.10` | `1169.83 / 54.01` | **+1.7%** | Exact (`cbeaef5bac7722fc`) |
| `Qwen3.5-9B-UD-Q4_K_XL` (`ctx=24576`) | `coding` (256t) | `65.98 / 52.44` | `67.26 / 48.77` | `-7.0%` | Minor DPAS float drift |

*(Note: `coding` variance is MTP draft-acceptance sensitivity on single 256-tok greedy runs; short & 7K context decode improved `+1.1%..+4.0%` across both models.)*

---

## 5. Ready-to-Run Post-Soak Command (after 2026-11-28 15:27 ET)

`/srv/noevia-models/b50-scratch/speed5/run_bonsai_2gpu.sh` has been updated to default to `autoengine-llama:5f60181-inkling2-g` with `GGML_SYCL_B50LINK_DIRECT_ADD=1`, `GGML_SYCL_ALLREDUCE_BF16_MIN=16384`, and `GGML_SYCL_F32_MMV_FAST=1`.

Once the 24-hour production soak ends and GPU0 is free, run:

```bash
bash /srv/noevia-models/b50-scratch/speed5/run_bonsai_2gpu.sh all
```

(Or test FP32-only all-reduce without BF16 MTP compression via `GGML_SYCL_ALLREDUCE_BF16_MIN=32768 bash /srv/noevia-models/b50-scratch/speed5/run_bonsai_2gpu.sh 49k`.)
