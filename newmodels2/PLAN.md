# B50 New Models & Quant Research Plan (`newmodels2`)

**Date:** 2026-11-15  
**Target host:** MS02 (`10.69.0.133`, 2x Intel Arc Pro B50 16 GB = `31.32 GiB` usable VRAM / `~28.5–29.0 GiB` safe `weights + KV` budget after compute/state buffers, 61.5 GiB system RAM)  
**Scope:** Research, GGUF inventory/downloads, KV/VRAM fit math, benchmark matrix, and draft `.conf` files under `~/noevia-work/agents/newmodels2/confs/`.  
**Unverified notice:** All runtime VRAM, context ceilings, `NVFP4`/`MXFP4` SYCL kernel execution, and tokens/sec figures below for newly downloaded/untested configs are **pre-run estimates marked UNVERIFIED** until `--smoke` / `evalq` runs execute on MS02.

---

## 0. Owner Notes & Existing MS02 Baseline

Per `~/noevia-work/agents/newmodels2/OWNER-NOTES.md` (`2026-11-15`):
- Optimize speed **without** dropping to low quality (rank speed only among quants that keep quality).
- If a 4-bit FP4 variant is needed, consider **MXFP4** (`GGML_TYPE_MXFP4`) and verify SYCL/Vulkan kernel support + KLD/smoke quality vs `UD-Q4_K_XL` before trusting it.
  - **Engine check (`~/noevia-work/autoengine/engine/llama`):** `ggml-sycl` implements `GGML_TYPE_MXFP4` (`vecdotq.hpp` `vec_dot_mxfp4_q8_1`, `dequantize.hpp`, `convert.cpp`, `cpy.hpp`) and `ggml-vulkan` implements `DATA_A_MXFP4` (`mul_mat_vecq.comp`, `mul_mmq_cm1_funcs.glsl`).
  - **HF availability:** **None** of the 7 target Hugging Face repos publish `MXFP4` GGUFs (`unsloth` only provides `UD-Q4_K_XL`, `Q4_0`, `Q4_1`, `UD-IQ4_XS` in 4-bit). Testing `MXFP4` would require local `llama-quantize` from `BF16` or an external repo.
- Run the benchmark matrix as scripts through `evalq` (reusing `research/r1prof` and existing drivers); any new tooling in Rust.

Relevant MS02 baselines already on disk (`~/noevia-work/evals/results/leaderboard.md`, `~/noevia-work/autoengine/RESULTS-PHASE1.md`, `~/noevia-work/newmodels/REPORT.md`):
- `q38-27b-v31` (`UD-Q4_K_XL` V3.1, 32K, thinking off): P1 knowledge `53.8`, math `100.0`, code `88.1`, tools `93.8*`, ifeval `100.0`; 128K `long_context_gate` **PASS** (`q38-27b-v31-lctx`); Phase 1 `@4K`: `21.6 t/s` (`041a-27b-mtp-n2`, MTP `n=2`, prefill `413.6 t/s`); prod config `28.3 t/s` (`q38-27b-v31-prod`, `b303b74-b50`, MTP `n=3`). Note `r1-flagsweep-27b` (`0615`) recommends keeping MTP `n=2`.
- `q38-27b-q6` (pre-V3.1 `UD-Q6_K_XL`, 32K, `dfd8e9bfdc67`): P1 knowledge `48.8`, math `100.0`, code `90.3`, tools `93.8*`, ifeval `100.0`; `29.4 t/s`, prefill `191.7 t/s`.
- `qwen3.8-flash-next-q4` (deleted `UD-Q4_K_XL` 111.3 GB): `mmlu_pro 80.0`, `gpqa 37.5`, `ifeval 96.5`, `humaneval 93.3`, `7.7 t/s`; active `Flash-Next GSQ-RCO IQ3_XXS` (`045d`): `19.3 t/s @4K` (UNCONFIRMED warm-cache, `245.7 t/s` prefill).
- `gemma4-e4b` (`UD-Q8_K_XL`): P1 knowledge `63.7`, math `95.0`, code `81.7`, tools `87.5*`, ifeval `100.0`, `30.87–31.1 t/s @4K`.
- `nemotron-bolt-e4b` (`UD-Q8_K_XL`): P1 mean `81.4` (knowledge `43.8`, math `95.0`, code `87.2`, tools `87.5*`, ifeval `93.1`), `33.42–33.7 t/s @4K`.
- `nemotron-bolt-74b` (`UD-Q4_K_XL`, 50.22 GB, `--n-cpu-moe 52`): P1 mean `80.7` (knowledge `37.5`, math `95.0`, code `87.2`, tools `82.5*`, ifeval `100.0`), `16.84–17.5 t/s @4K`, `79.2–442 t/s` prefill.

---

## 1. Repository Quant Inventory & MS02 Disk Status

All sizes verified via public Hugging Face API (`https://huggingface.co/api/models/<repo>?blobs=true`, no tokens).

### 1.1 `unsloth/Qwen3.8-27B-GGUF` (Dense 27B + MTP, `arch=qwen35`, 256K native ctx)
| Quant | Filename | Exact Bytes | GB (10^9) | GiB (2^30) | On Disk Before | Notes |
|---|---|---:|---:|---:|---|---|
| BF16 (2 shards) | `BF16/Qwen3.8-27B-BF16-00001..2.gguf` | 54,657,735,616 | 54.66 | 50.90 | No | Too large for VRAM |
| **Q8_0** | `Qwen3.8-27B-Q8_0.gguf` | 29,047,086,048 | **29.05** | **27.05** | **Downloading** | 8-bit ceiling candidate |
| UD-Q8_K_XL | `Qwen3.8-27B-UD-Q8_K_XL.gguf` | 31,457,991,680 | 31.46 | 29.30 | No | Not V3.1; exceeds 2x16 GB VRAM |
| UD-Q8_K_L | `Qwen3.8-27B-UD-Q8_K_L.gguf` | 28,045,695,904 | 28.05 | 26.12 | No | Not V3.1 |
| **UD-Q6_K_XL (V3.1)** | `Qwen3.8-27B-UD-Q6_K_XL.gguf` | 25,299,061,664 | **25.30** | **23.56** | **Downloading** | V3.1; 64K `f16` / 128K `q8_0` KV |
| UD-Q6_K_L (V3.1) | `Qwen3.8-27B-UD-Q6_K_L.gguf` | 24,181,549,984 | 24.18 | 22.52 | No | V3.1 |
| UD-Q6_K_M (V3.1) | `Qwen3.8-27B-UD-Q6_K_M.gguf` | 23,087,180,704 | 23.09 | 21.50 | No | V3.1 |
| UD-Q6_K (V3.1) | `Qwen3.8-27B-UD-Q6_K.gguf` | 21,980,441,504 | 21.98 | 20.47 | No | V3.1; borderline 128K `f16` KV |
| UD-Q5_K_XL (V3.1) | `Qwen3.8-27B-UD-Q5_K_XL.gguf` | 20,976,962,464 | 20.98 | 19.54 | No | V3.1; tight 128K `f16` KV |
| UD-Q5_K_M / S (V3.1) | `Qwen3.8-27B-UD-Q5_K_M/S.gguf` | 19.87B / 18.76B | 19.87 / 18.76 | 18.51 / 17.48 | No | V3.1 |
| **UD-Q4_K_XL (V3.1)** | `Qwen3.8-27B-UD-Q4_K_XL.gguf` | 17,659,407,264 | **17.66** | **16.45** | **Yes (`qwen3.8-27b-v31/`)** | **Current primary quant** (also pre-V3.1 `17.56 GB` in `qwen3.8-27b/`) |
| Q4_1 / Q4_0 / UD-Q4_K_M/S | `...` | 17.54B / 16.06B / 16.56B / 15.36B | 15.36–17.54 | 14.30–16.34 | No | Lower quality than UD-Q4_K_XL |
| UD-IQ4_XS (V3.1) | `Qwen3.8-27B-UD-IQ4_XS.gguf` | 14,352,911,264 | 14.35 | 13.37 | No | - |
| 3-bit / 2-bit / 1-bit | `UD-Q3_K_XL`, `UD-IQ3_S/XXS`, `UD-Q2_K_XL`, `UD-IQ2_*`, `UD-IQ1_*` | 6.19B–13.15B | 6.19–13.15 | 5.77–12.24 | No | 3-bit not updated to V3.1 |
| Aux | `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` (1.37 GB, on disk), `mmproj-BF16/F16` (0.93 GB), `imatrix_unsloth.gguf` (13.6 MB) | - | - | - | Partial | Built-in MTP block already inside V3.1 GGUF |

### 1.2 `unsloth/Qwen3.8-Flash-Next-GGUF` & `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (`arch=qwen4exp`)
| Repo / Quant | Total Bytes | GB (10^9) | GiB (2^30) | Shards | On Disk |
|---|---:|---:|---:|---:|---|
| `unsloth`: `Q8_0` | 228,225,033,248 | 228.23 | 212.54 | 6 | No |
| `unsloth`: `UD-Q6_K_XL` | 169,165,370,688 | 169.17 | 157.55 | 6 | No |
| `unsloth`: `UD-Q5_K_XL` | 158,285,971,744 | 158.29 | 147.42 | 6 | No |
| `unsloth`: `UD-Q4_K_XL` | 111,334,654,782 | 111.33 | 103.69 | 4 | **Deleted** (`newmodels/DELETIONS.tsv`) |
| `unsloth`: `UD-IQ4_XS` | 93,672,359,726 | 93.67 | 87.24 | 4 | No |
| `unsloth`: `UD-Q3_K_XL` | 89,464,948,506 | 89.46 | 83.32 | 4 | No |
| `unsloth`: `UD-IQ3_XXS` | 83,626,438,362 | 83.63 | 77.88 | 4 | No |
| `unsloth`: `UD-Q2_K_XL` | 79,580,752,666 | 79.58 | 74.12 | 4 | No |
| `unsloth`: `UD-IQ2_XS` | 75,832,093,338 | 75.83 | 70.62 | 3 | No |
| `unsloth`: `UD-Q2_0` | 70,549,891,738 | 70.55 | 65.70 | 3 | No |
| `unsloth`: `UD-IQ1_M` / `UD-IQ1_S` | 68.01B / 66.38B | 68.01 / 66.38 | 63.34 / 61.82 | 3 | No |
| `ISTA-DASLab`: `IQ3_S` | 83,617,662,656 | 83.62 | 77.87 | 2 | No |
| **`ISTA-DASLab`: `IQ3_XXS`** | 75,839,998,528 | **75.84** | **70.63** | 2 | **Yes (`qwen3.8-flash-next-iq3xxs/IQ3_XXS/`)** |
| `ISTA-DASLab`: `Q2_0` / `IQ2_XS` | 66.42B / 68.03B | 66.42 / 68.03 | 61.86 / 63.36 | 2 | No |
| Aux | `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` (`2.79 GB`, on disk); `unsloth` `mtp-Q8_0` (`4.14 GB`); `mmproj` (`0.91 GB`) | - | - | - | Partial |

### 1.3 `unsloth/flint-GGUF` (Recursive Flint Preview, `arch=flint`, MoE 256x2.1B, 6+2 active)
| Quant | Filename | Exact Bytes | GB (10^9) | GiB (2^30) | On Disk | Notes |
|---|---|---:|---:|---:|---|---|
| BF16 (3 shards) | `BF16/flint-BF16-00001..3.gguf` | 79,576,479,200 | 79.58 | 74.11 | No | - |
| **Q8_0** | `flint-Q8_0.gguf` | 42,301,076,928 | **42.30** | **39.40** | **Downloading** | No `UD-Q8_K_XL` exists; RAM-tiered on B50 |
| UD-Q6_K_XL | `flint-UD-Q6_K_XL.gguf` | 36,319,999,424 | 36.32 | 33.83 | No | Also exceeds 2x16 GB VRAM |
| UD-Q5_K_XL | `flint-UD-Q5_K_XL.gguf` | 29,919,491,520 | 29.92 | 27.86 | No | Very tight on VRAM |
| **UD-Q4_K_XL** | `flint-UD-Q4_K_XL.gguf` | 25,054,688,704 | **25.05** | **23.33** | **Yes (`flint/`)** | Fits 100% in VRAM up to ~192K `f16` KV |
| UD-Q3_K_XL / UD-Q2_K_XL / UD-IQ* | `flint-UD-*.gguf` | 11.35B–18.49B | 11.35–18.49 | 10.57–17.22 | No | - |

### 1.4 `unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF` (`arch=gemma4`, 8B / ~4B eff.)
| Quant | Filename | Exact Bytes | GB (10^9) | GiB (2^30) | On Disk |
|---|---|---:|---:|---:|---|
| **BF16** | `NVIDIA-Nemotron-3.5-Bolt-E4B-BF16.gguf` | 15,053,099,936 | **15.05** | **14.02** | **Downloading** (no F16 exists) |
| **UD-Q8_K_XL** | `NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q8_K_XL.gguf` | 8,192,955,584 | **8.19** | **7.63** | **Yes (`nemotron-bolt-e4b/`)** |
| UD-Q6_K_XL / Q5 / Q4 / Q3 / Q2 / IQ | `...` | 3.53B–7.26B | 3.53–7.26 | 3.29–6.76 | No |
| Aux | `dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf` (`398.9 MB`), `mmproj-BF16/F16/Q8_0` (`0.99/0.99/0.56 GB`) | - | - | - | No |

### 1.5 `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF` vs `unsloth/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-GGUF` (`arch=nemotron_h_moe`)
- **NVIDIA 24GB build:**
  - `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf`: `22,018,326,528 B` (**22.02 GB / 20.51 GiB**) — **Downloading**
  - `mmproj-NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf`: `1,733,692,736 B` (1.73 GB) — not downloaded (text evals)
  - Optional DFlash drafter in separate repo `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr-GGUF` (also `unsloth` has `dflash-NVIDIA-Nemotron-3.5-Bolt-74B-A9B-NVFP4.gguf` at `998.2 MB`).
- **Unsloth 74B-A9B quants** (quantized from parent `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16`):
  - `BF16` (4 shards): `148.21 GB` (138.03 GiB)
  - `Q8_0` (3 shards): `78.85 GB` (73.44 GiB)
  - `UD-Q6_K_XL` (3 shards): `72.39 GB` (67.42 GiB)
  - `UD-Q5_K_XL` (3 shards): `58.91 GB` (54.87 GiB)
  - `UD-Q4_K_XL` (3 shards): `50,219,478,368 B` (**50.22 GB / 46.77 GiB**) — **Already on disk (`nemotron-bolt-74b/UD-Q4_K_XL/`)**, runs RAM-tiered (`--n-cpu-moe 52`)
  - `UD-Q3_K_XL` / `UD-IQ3_XXS` / `UD-Q2_K_XL`: `39.03 GB` / `31.56 GB` / `28.75 GB`
  - `UD-IQ2_M` / `UD-IQ2_XXS` / `IQ2_XXS`: `24.61 GB` / `22.02 GB` / `22.02 GB`
  - `UD-IQ1_M` / `UD-IQ1_S`: `20.31 GB` / `18.51 GB`

---

## 2. Qwen3.8-27B Quant & Context Analysis

- **Current quant:** `qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf` (**UD-Q4_K_XL V3.1**, `17.66 GB / 16.45 GiB`).
- **KV cache math (`arch=qwen35`, verified from GGUF metadata + `ctx500k/kvmath.py`):**
  - 65 blocks (64 LM layers + 1 built-in MTP block). `full_attention_interval = 4` -> **16 full-attention layers** (`4 KV heads x 256 head_dim`) + **48 DeltaNet recurrent layers** (constant state memory, independent of context length).
  - **`f16` KV rate:** `16 * 2 (K+V) * 4 * 256 * 2 B = 65,536 B/tok` = **`64 KiB/tok`** (`2.00 GiB @ 32K`, `4.00 GiB @ 64K`, `8.00 GiB @ 128K`, `16.00 GiB @ 256K`).
  - **`q8_0` KV rate:** `34/32 * 0.5 * 64 KiB =` **`34 KiB/tok`** (`1.06 GiB @ 32K`, `2.13 GiB @ 64K`, `4.25 GiB @ 128K`, `8.50 GiB @ 256K`).
- **VRAM budget on 2x B50:** `31.32 GiB` usable total (`15.66 GiB/GPU`). Subtracting compute buffers (`-ub 1024 -b 2048`), DeltaNet states, and built-in MTP block (`~1.8–2.5 GiB` across 2 GPUs, plus tensor-split uneven balance margin) leaves **`~28.5–29.0 GiB` safe** (`~29.5 GiB` hard ceiling) for **`weights + KV`**.

| Quant | Disk Size | GiB | Safe Headroom (`28.8 GiB - W`) | Max `f16` KV Ctx (est.) | Max `q8_0` KV Ctx (est.) | Plausibly 128K+? |
|---|---:|---:|---:|---:|---:|---|
| **UD-Q4_K_XL (V3.1)** | 17.66 GB | 16.45 | ~12.35 GiB | **~195K** | **~360K** (256K native) | **Yes (`f16` KV PASS)** |
| UD-Q5_K_XL (V3.1) | 20.98 GB | 19.54 | ~9.26 GiB | ~145K | ~270K | Yes (`f16` tight; `q8_0` easy) |
| UD-Q6_K (V3.1) | 21.98 GB | 20.47 | ~8.33 GiB | ~131K | ~245K | Borderline `f16`; **Yes `q8_0`** |
| **UD-Q6_K_XL (V3.1)** | 25.30 GB | 23.56 | ~5.24 GiB | **~82K** (`64K` safe) | **~153K** (`128K` safe) | **Yes with `q8_0` KV** (No with `f16`) |
| UD-Q8_K_L (not V3.1) | 28.05 GB | 26.12 | ~2.68 GiB | ~40K | ~75K | **No** |
| **Q8_0** | 29.05 GB | 27.05 | ~1.75 GiB | ~24K (`32K` OOM risk) | **~48K** (`32K` safe) | **No** |
| UD-Q8_K_XL (not V3.1) | 31.46 GB | 29.30 | <0 GiB | **OOM (0K)** | **OOM (0K)** | **No — does not fit 2x16 GB** |

- **Published quality evidence:**
  - **Unsloth V3.1 (`https://unsloth.ai/docs/models/qwen3.8`):** Updated 2-bit, 4-bit, 5-bit, and **6-bit** GGUFs (`UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K*`) on Nov 11 (`+5–10%` avg accuracy on 256K agentic Terminal-Bench 2.1 / DeepSWE v1.1 and 128K LiveCodeBench / GPQA / MMLU-Pro / AIME25; KLD reduced across most domains). Unsloth did **not** update 3-bit or `UD-Q8_K_XL`, and does not publish a numeric per-quant KLD table on the model card (plots only).
  - **Community KLD (AtomicChat) + MS02 P1:** AtomicChat reported `UD-Q4_K_XL` KLD `0.00955` vs BF16 (and `0.00472` vs `0.00467` for `Q8_0` at 160K context). On MS02 P1 (`32K`), `q38-27b-v31` (`UD-Q4_K_XL` V3.1) already scored **88.1** code / **53.8** knowledge / **100** math & ifeval vs pre-V3.1 `q38-27b-q6` (`UD-Q6_K_XL`) at **90.3** code / **48.8** knowledge / **100** math & ifeval.
- **27B Quant Recommendation:**
  1. **Keep `UD-Q4_K_XL` (V3.1) as the primary 128K+ production quant** — only tested quant that comfortably clears 128K+ with `f16` KV and high throughput (`21.6–28.3 t/s` with MTP).
  2. **Benchmark `UD-Q6_K_XL` (V3.1)** at **`64K f16`** and **`128K q8_0` KV** to quantify the real V3.1 Q4 vs Q6 quality delta (higher `XL` precision on attention/dense tensors while still reaching 128K via `q8_0` KV).
  3. **Benchmark `Q8_0` at `32K q8_0` KV** as the 8-bit quality/KLD ceiling (note `Q8_0` cannot reach 128K in VRAM, and `UD-Q8_K_XL` at 29.30 GiB does not fit at all — **skipped**). If 128K **`f16`** KV at Q6 proves necessary and `UD-Q6_K_XL` cannot hold 128K `f16`, fallback candidate is `UD-Q6_K` (20.47 GiB, borderline 128K `f16`) or `UD-Q5_K_XL` (19.54 GiB).

---

## 3. Flint & Arch/Image Support Check

### 3.1 Architecture & Kernel Support (`~/noevia-work/autoengine/engine/llama` + Docker Images)
- **`~/noevia-work/autoengine/engine/llama/src/llama-arch.cpp`:**
  - `LLM_ARCH_FLINT` (`"flint"`, `src/models/flint.cpp`, upstream PR `#30928` commit `a37cc4610`) — **SUPPORTED**
  - `LLM_ARCH_NEMOTRON_H_MOE` (`"nemotron_h_moe"`) — **SUPPORTED** (with `ssm_in_s` / `ssm_out_s` `.scale` tensors)
  - `LLM_ARCH_GEMMA4` (`"gemma4"`) — **SUPPORTED**
  - `LLM_ARCH_QWEN35` (`"qwen35"`), `LLM_ARCH_QWEN4EXP` (`"qwen4exp"`) — **SUPPORTED**
  - `llama_model_dflash` (`src/models/dflash.cpp`) — **SUPPORTED**
- **SYCL & Vulkan Quant Kernels (`ggml-sycl/` & `ggml-vulkan/`):**
  - `GGML_TYPE_NVFP4` (`T40`): `ggml-sycl` has `mmvq.cpp` (`launch_mul_mat_vec_q` / `launch_mul_mat_vec_q_moe` w/ `vec_dot_nvfp4_q8_1`), `dequantize.hpp`, `cpy.cpp`, `getrows.cpp`, `set_rows.cpp`, and `ggml-vulkan` has `DATA_A_NVFP4`.
  - `GGML_TYPE_MXFP4`: `ggml-sycl` has `vecdotq.hpp`, `dequantize.hpp`, `convert.cpp`, `cpy.hpp`, and `ggml-vulkan` has `DATA_A_MXFP4`.
- **Docker images on MS02:**
  - **Use `autoengine-llama:2dd4f55-master`** (or `51da580-live`, `b303b74-b50`, or `llama-sycl:459ab1cd-combo-b50`) — all include `flint`, `nemotron_h_moe`, `gemma4`, `qwen35`, `qwen4exp`, `dflash`, `NVFP4`, and `MXFP4`.
  - **CRITICAL WARNING:** `ghcr.io/ggml-org/llama.cpp@sha256:dfd8e9bfdc67` (currently `b11804`, commit `c7fc50941`, which `evals/run-model.sh` defaults to when `IMG=` is omitted) **predates PR `#30928` (`flint`)**! Every draft conf sets `IMG=autoengine-llama:2dd4f55-master` explicitly.

### 3.2 Flint Quant & Fit Analysis
- **Architecture (`flint-UD-Q4_K_XL.gguf` metadata):** `arch=flint`, 49 layers: **14 full NoPE layers** (4 KV heads x 128 dim = **`28 KiB/tok` `f16` KV**, **`14.875 KiB/tok` `q8_0` KV**) + **35 SWA-513 layers** (`0.12 GiB` fixed SWA cache with `--swa-full` off). NoPE full layers extrapolate natively past 262K without YaRN.
- **Flint Q8 pick:** `flint-Q8_0.gguf` (`42.30 GB / 39.40 GiB`; no `UD-Q8_K_XL` exists).
- **Does Flint Q8 fit 2x16 GB VRAM?** **No.** `39.40 GiB > 31.32 GiB` usable VRAM. It must run **RAM-tiered** via `--n-cpu-moe 22..24` (`~17.8–19.4 GiB` routed experts in RAM inside `--memory=31g`, `~20.0–21.6 GiB` attention + dense + remaining experts on 2x B50), leaving plenty of VRAM for `32K` (`0.98 GiB` `f16`) or `128K` (`3.62 GiB` `f16`) KV cache.
- Meanwhile, **`flint-UD-Q4_K_XL.gguf` (`25.05 GB / 23.33 GiB`)** already on disk fits **100% in 2x16 GB VRAM** up to **~192K `f16` KV** (and `262K` with `q8_0` KV or `512K f16` with `--fit` expert spill per `ctx500k/REPORT.md`).

---

## 4. Bolt-E4B & Bolt-74B-A9B Analysis

### 4.1 Nemotron-3.5-Bolt-E4B (`arch=gemma4`)
- **16-bit vs Q8 files:** 16-bit is `NVIDIA-Nemotron-3.5-Bolt-E4B-BF16.gguf` (`15.05 GB / 14.02 GiB`; no F16 file in repo). Q8 is `UD-Q8_K_XL` (`8.19 GB / 7.63 GiB`, already on disk).
- **KV & GPU fit (`gemma4`, 42 layers = 7 global `2x512` + 35 SWA-512 `2x256` -> `28 KiB/tok` `f16` KV + `0.12 GiB` SWA):**
  - `UD-Q8_K_XL` (`7.63 GiB`): fits on **1 GPU (`DEV=0`)** up to ~192K `f16` KV (`128K f16` = ~`12.2 GiB` total).
  - `BF16` (`14.02 GiB`): **borderline/OOM on 1 GPU** at 32K (`14.02 + 1.0 + ~1.0 > 15.66 GiB`), so use **2 GPUs (`DEV=01 SPLIT=layer`)** where it fits cleanly up to `128K` (`3.62 GiB` KV, total `~18.8 GiB`) and even `256K` (`~22.3 GiB`).
- **Draft note:** Existing `nemotron-bolt-e4b.conf` uses Gemma-4's `mtp-gemma-4-E4B-it.gguf`; Unsloth's repo also ships `dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf` (`398.9 MB`), untested here.

### 4.2 Nemotron-3.5-Bolt-74B-A9B-24GB vs Unsloth 74B-A9B
Inspected directly via HTTP Range header on `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf` and NVIDIA's model card:
- **What the NVIDIA `24GB` build is:** **Not** a standard 2-bit quant of the Unsloth 74B-BF16 checkpoint. NVIDIA compressed `Super-VL-120B-A12B` via **Star Elastic** router-guided search (120B tokens KD) + **QAD** (Quantization-Aware Distillation with Modelopt) specifically targeting `<24 GB` footprint at 128K context (`RTX 4090 / 5090 / Spark`).
- **Architecture & MoE active count:** Yes, it is a **74B total / 9B active** `nemotron_h_moe` **LatentMoE** (`moe_latent_size=1024`, 88 layers: 40 MoE layers with heterogeneous expert counts up to 496 experts and **top-9 active + 1 shared expert**, 40 Mamba-2 SSM layers, and **8 attention layers** with **2 KV heads x 128 head_dim**).
- **Exact tensor quant mix (from GGUF header inspection):**
  - `IQ2_XXS`: routed & shared MoE experts (`67.91B` params)
  - `NVFP4` (`GGML_TYPE_NVFP4`, type 40) + `F32` `.scale` tensors (`ssm_in_s`/`ssm_out_s`): Mamba-2 SSM layers (`4.38B` params)
  - `Q8_0`: attention (`attn_q/k/v/output`), token embeddings, `output.weight`, and LatentMoE projections (`1.69B` params)
- **Context & B50 fit:** Supports up to **256K native context**. With only 8 attention layers (2x128 KV), KV cost is just **`8 KiB/tok` `f16`** (`0.25 GiB @ 32K`, `1.00 GiB @ 128K`, **`2.00 GiB @ 256K`**), plus ~0.5–1.0 GiB Mamba state. Total weights = `20.51 GiB` -> fits **100% in 2x16 GB B50 VRAM** up to the full **256K `f16` KV** (`~24.3 GiB` total) with **zero `--n-cpu-moe` CPU offload**! (Contrast Unsloth `UD-Q4_K_XL` at `50.22 GB` which requires `--n-cpu-moe 52` RAM tiering at `16.8–17.5 t/s`.)
- **Caveat (UNVERIFIED):** First model on B50 combining `IQ2_XXS` + `NVFP4` Mamba weights; run `--smoke` first on `autoengine-llama:2dd4f55-master` to verify SYCL `NVFP4` + `.scale` accuracy and speed.

---

## 5. Downloads & Free Space Status

Downloaded sequentially (1 at a time, resumable `curl -C -`, verified byte size + SHA256 against HF API, `150 GiB` = `161.06 GB` free-space floor on `/srv/noevia-models`, starting from `527.85 GB` free):

| Slot | Target Folder (`/srv/noevia-models/candidates/hf-downloads/...`) | File | Target Size | Status |
|---|---|---|---|---|
| 1 | `nemotron-bolt-e4b-bf16/` | `NVIDIA-Nemotron-3.5-Bolt-E4B-BF16.gguf` | `15,053,099,936 B` (15.05 GB) | Downloading / pending verification |
| 2 | `nemotron-bolt-74b-24gb/` | `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf` | `22,018,326,528 B` (22.02 GB) | Queued in `download.py` |
| 3 | `qwen3.8-27b-v31-q6/` | `Qwen3.8-27B-UD-Q6_K_XL.gguf` | `25,299,061,664 B` (25.30 GB) | Queued in `download.py` |
| 4 | `qwen3.8-27b-q8/` | `Qwen3.8-27B-Q8_0.gguf` | `29,047,086,048 B` (29.05 GB) | Queued in `download.py` |
| 5 | `flint-q8/` | `flint-Q8_0.gguf` | `42,301,076,928 B` (42.30 GB) | Queued in `download.py` |
| - | Skipped (`Qwen3.8-27B-UD-Q8_K_XL.gguf`) | `31.46 GB / 29.30 GiB` | - | **Skipped:** exceeds 2x16 GB B50 VRAM |

*(Section 5 will be updated with final verified `DONE` / SHA256 / `df` values when `download.py` finishes.)*

---

## 6. Recommended Benchmark Matrix & Draft Configs

All 13 draft configs live under `~/noevia-work/agents/newmodels2/confs/` (NOT copied to `evals/models/`). Execute via `evalq` in `IMG=autoengine-llama:2dd4f55-master` (or `b303b74-b50` for 27B trimts checks).

| Conf (`confs/<name>.conf`) | Model & Quant | Placement | Ctx | KV Type | Priority / Goal |
|---|---|---|---:|---|---|
| `q38-27b-v31-q4-lctx.conf` | 27B `UD-Q4_K_XL` V3.1 | 2 GPU `tensor`, MTP n2 | 128K (test to 192K) | `f16` | Baseline max-ctx + MTP |
| `q38-27b-v31-q6.conf` | 27B `UD-Q6_K_XL` V3.1 | 2 GPU `tensor`, MTP n2 | 64K | `f16` | Q6 vs Q4 quality delta |
| `q38-27b-v31-q6-lctx.conf` | 27B `UD-Q6_K_XL` V3.1 | 2 GPU `tensor`, MTP n2 | 128K | `q8_0` | Q6 max-ctx (128K) |
| `q38-27b-q8.conf` | 27B `Q8_0` | 2 GPU `tensor` (or `layer` fallback), MTP n2 | 32K | `q8_0` | 8-bit quality ceiling |
| `qwen3.8-flash-next-iq3xxs-lctx.conf` | Flash-Next `GSQ-RCO IQ3_XXS` | 2 GPU `layer` + `--n-cpu-moe 43` | 128K (256K stretch) | `f16` | Flash-Next max-ctx (`24 KiB/tok`) |
| `flint-q4-lctx.conf` | Flint `UD-Q4_K_XL` | 2 GPU `layer` (55,45) | 128K (192K `f16` / 262K `q8_0` max) | `f16` | Light Flash-Next alternative (VRAM) |
| `flint-q8.conf` | Flint `Q8_0` | 2 GPU `layer` + `--n-cpu-moe 22` | 32K | `f16` | Preferred Q8 quality vs Q4/Flash-Next |
| `flint-q8-lctx.conf` | Flint `Q8_0` | 2 GPU `layer` + `--n-cpu-moe 24` | 128K | `f16` | Flint Q8 max-ctx |
| `nemotron-bolt-e4b-q8.conf` | Bolt-E4B `UD-Q8_K_XL` | 1 GPU (`DEV=0`) | 32K (fits 128K) | `f16` | Compare vs `gemma4-e4b` (w/ & w/o draft) |
| `nemotron-bolt-e4b-bf16.conf` | Bolt-E4B `BF16` | 2 GPU `layer` (55,45) | 32K | `f16` | 16-bit vs `UD-Q8_K_XL` quality/speed |
| `nemotron-bolt-e4b-bf16-lctx.conf` | Bolt-E4B `BF16` | 2 GPU `layer` (55,45) | 128K | `f16` | 16-bit long-context check |
| `nemotron-bolt-74b-24gb.conf` | Bolt-74B-A9B `24GB` (`IQ2+NVFP4+Q8`) | 2 GPU `layer` (55,45), **0 CPU MoE** | 32K | `f16` | Compare vs 27B speed & `UD-Q4_K_XL` 74B |
| `nemotron-bolt-74b-24gb-lctx.conf` | Bolt-74B-A9B `24GB` | 2 GPU `layer` (55,45), **0 CPU MoE** | 256K | `f16` | Full 256K in VRAM (`2.00 GiB` KV) |

*(Note: verify `DENV=""` in `run-model.sh` vs `split=layer`, and smoke-test Bolt-74B-24GB before P1 due to `NVFP4` Mamba weights. If `NVFP4` or `Q8_0` 27B tensor-split OOMs on initial load, switch `q38-27b-q8.conf` to `SPLIT=layer -ts 55,45` or drop MTP `--spec-*` first.)*
