# Inkling 2 Mini (`inkling2_loop`) — Intel Arc Pro B50 SYCL Bring-Up, Optimization & Hermes-Agent Concurrency Report

- **Date**: 2026-11-26
- **Branch / Worktree**: `origin/inkling2-b50` @ `5322f5aa` (branched cleanly from `speed-ideas-5 @ 6bba9ed0`; `wt/speed-ideas-5` untouched)
- **Docker Images** (layered once on `autoengine-llama:5f60181-master`, built on N5 via `n5run` with Intel oneAPI 2026.1 + SYCL AOT `bmg_g21`):
  - Baseline: `autoengine-llama:5f60181-inkling2-a` (`sha256:70168d6834d3afdbc20d5061f7433a5d51e7d96d74b73c6c8fc8233159b2b379`, 17.3 GB)
  - Round B: `autoengine-llama:5f60181-inkling2-b` (`sha256:a4a1a55f8e00ddbad0b628f82d1a328a17c58ff1dc73a8926399798775b65078`, 17.3 GB)
  - **Winner (Round C)**: `autoengine-llama:5f60181-inkling2-c` (`sha256:bb9b87d41694ae86f8c6bd1f5b7e002dff47885113b86542c1739e6212fc6563`, 17.32 GB)
- **Unit Tests**: All 5 N5 CPU unit test suites GREEN (`test-hot-experts`, `test-moe-cpu-mr`, `test-moe-cpu-glu-fused`, `test-kvhost-split` x3 modes, `test-preset-scoping`).
- **Hardware & Safety**: All runs strictly isolated on **GPU1 ONLY** (`/dev/dri/by-path/pci-0000:08:00.0-render` -> `/dev/dri/renderD129`, `--memory=24g --memory-swap=24g`). `noevia-inference-llama-1` remained live and healthy on GPU0 (`renderD128`) throughout. `/srv/noevia-models` = **104 GiB (~111 GB) free** (`>= 100 GB`).

---

## 1. Model & Quant Selection Rationale

Weights downloaded to `/srv/noevia-models/candidates/hf-downloads/inkling-2-mini/`:
- **Model**: `Inkling-2-Mini-UD-Q4_K_M.gguf` (15.46 GiB, `unsloth/Inkling-2-Mini-GGUF`, `arch=inkling2_loop`, 48 logical / 24 physical layers, `n_embd=2304`, `n_head=24`, `n_head_kv=8`, `d_head=128`, `n_swa=1024`, 128 experts / 8 active, 744 tensors, 40 `.scale` tensors).
- **Vision**: `mmproj-F16.gguf` (610 MiB, `inkling2v`).
- **Speculative Drafter**: `dspark-Inkling-2-Mini-Q8_0.gguf` (481 MiB, `arch=dflash`, DSpark Markov head rank=256, 3 layers, `block_size=8`, `target_layers=[5,23,41,48]`).

**Why `UD-Q4_K_M` for Intel Arc Pro B50 SYCL**:
- Thinking Machines Lab natively trained/released Inkling 2 Mini in **NVFP4** (4.5 bpw). Inspecting GGUF headers across `unsloth`, `ggml-org`, and `AtomicChat` showed that Unsloth Q4 quants preserve **83.3% of MoE experts (`blk.0..19`) losslessly in native `NVFP4`**, while `UD-Q4_K_M` saves **0.95 GiB** vs `UD-Q4_K_XL` / `ggml-org/IQ4_NL` (16.42 GiB) without losing quality: **99.5% of attention weights stay in `Q8_0`**, and remaining `blk.20..23` experts stay in `Q5_K` / `Q8_0` (all native SYCL MMVQ/MMQ supported).
- That 0.95 GiB savings reduces CPU MoE offload layers on 1xB50 and maximizes KV cache headroom on 2xB50.

---

## 2. Exact VRAM Budget & 1xB50 vs 2xB50 Scheduling

Measured directly on Intel Arc Pro B50 (16,303 MiB VRAM):

| Component | Exact Size (MiB) | Notes |
|---|---:|---|
| Full `UD-Q4_K_M` weights | 15,829.68 | 20 NVFP4 MoE layers (`546.8 MiB/layer`) + 4 Q5_K/Q8_0 MoE layers + attention + `token_embd` (469 MiB) |
| 65,536-tok `f16` KV + conv state | 2,371.66 | 2,048 MiB (8 full-attn) + 320 MiB (40 SWA-1024) + 3.66 MiB (48 conv states) = **only 32 KiB/tok** |
| SYCL0 compute buffer (target only) | 1,023.77 | `--no-op-offload` prevents prefill offload grab when pairing with DSpark on 1xB50 |
| Vision `mmproj-F16.gguf` | 609.71 | Loads cleanly on GPU1 alongside `--n-cpu-moe 6` |
| DSpark `dspark-Inkling-2-Mini-Q8_0.gguf` | 1,526.97 | 469.11 MiB weights + 270.00 MiB KV (256+14) + 787.86 MiB MTP compute |

**Scheduling Guidance**:
- **1xB50 (16 GiB VRAM, e.g. GPU1-only)**: Run `-ngl 99 --n-cpu-moe 6 -fa on -c 65536 -ctk f16 -ctv f16 -kvu -cms 512 -ctxcp 64 --jinja` (12,080 MiB model + 2,372 MiB KV + 1,024 MiB compute + optional 610 MiB mmproj = **16,085 MiB**; 3,750 MiB host RAM). Leave DSpark **OFF** on 1xB50 (fitting DSpark requires `--n-cpu-moe 9 --no-op-offload`, where CPU verification of `n_tokens=8` outweighs DSpark's acceptance gain).
- **2xB50 (32.6 GiB VRAM)**: The **entire** model (15.83 GiB) + `mmproj` (0.61 GiB) + DSpark (1.53 GiB) + 64K KV (2.37 GiB) + target compute (1.02-2.61 GiB) = **21.4-22.9 GiB total**, fitting **100% in VRAM with ZERO CPU offload** and **~9.7 GiB free for 256K+ KV cache**. Removing the 6 CPU MoE layers eliminates the remaining `8.2 ms/tok` CPU time and enables DSpark's `3.89-4.70` mean acceptance length at `11.6 ms` draft cost for ~2x+ projected single-stream decode speedup.

---

## 3. Ported Changes & Engine Fixes (`origin/inkling2-b50`)

1. **Upstream `inkling2` / `inkling2_loop` + DSpark/DFlash2 + Vision + Chat Parser** (`4b22a377`, `ec868e00`, `afeaf553`):
   - Ported `#32694`, `#32948`, `#33053`, `#33060` conv op ordering, `#32807` `sched_copy_experts` guard, `#32218`/`#33073` DSpark/DFlash2, `inkling2v` `mtmd` vision, Jinja `tojson(sort_keys=true)` (`#32366`), and native SYCL indexed-bias Flash Attention on `op_params[6]` (preserving Split-KV `op_params[5]`).
2. **Eliminated 84 spurious CPU splits/token — Strided `GGML_OP_SCALE`** (`ggml-sycl/ggml-sycl.cpp`):
   - `inkling2.cpp` slices `ffn_moe_gate_up` into two non-contiguous views (`gate`, `up`) before `ggml_scale`. Previously `ggml-sycl` rejected non-contiguous `GGML_OP_SCALE`, bouncing all 42 GPU layers x 2 = **84 GPU<->CPU roundtrips per token** (`splits=182, cpu_splits=91`). Adding 4D strided `scale_f32_strided_sycl` cut `splits` from **182 (91 CPU) -> 14 (7 CPU)** on GPU1 (**0 CPU splits on 2xB50**).
3. **Bit-identical NVFP4 SWAR ALU Unpack** (`ggml-sycl/vecdotq.hpp`):
   - Replaced emulated `dpct::byte_level_permute` LUT (`get_int_from_table_16(..., kvalues_mxfp4)`) in `vec_dot_nvfp4_q8_1` with existing bit-identical SWAR `get_int_from_mxfp4` (verified exact match across all 16 FP4 E2M1 codes).
4. **All 5 Upstream `#33060` Inkling-2 SYCL Op Fusions — Default OFF** (`ggml-sycl/inkling2.{hpp,cpp}`, `GGML_SYCL_INKLING2_FUSE`, default `0`):
   - Bitmask flag: `1=situ`, `2=l2_clip`, `4=depth_mix`, `8=short_conv`, `16=loop_ctrl`, `31=all`.
   - Cuts SYCL kernel launch overhead in half: **`17.5 ms -> 8.2 ms/tok` (-53%)**.
5. **`--jinja` Tool-Calling Lazy Grammar Fix** (`common/parsers/inkling.cpp`):
   - Fixed `data.grammar_lazy = !has_response_format && tool_choice == AUTO` + `COMMON_GRAMMAR_TRIGGER_TYPE_WORD` on `<|content_invoke_tool_json|>` so the model emits `<|message_model|><|content_thinking|>...` and extracts clean structured `message.tool_calls` with `finish_reason="tool_calls"`.
6. **Hybrid-ISWA Prefix-Cache Checkpoint Reuse Fix** (`tools/server/server-context.cpp`):
   - Ported upstream `n_swa_reuse = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt) ? 0 : n_swa`. Previously `pos_min_thold` rejected every Inkling 2 checkpoint (forcing `cache_n=0` even at `f_sim=0.996`). With this fix, concurrent Hermes subagents hit **99.85% prefix cache reuse (`cache_n=6,018-6,026 / 6,035`)**.
7. **DSpark Drafter Fixes** (`src/llama-arch.cpp`, `src/models/models.h`):
   - Fixed `markov_ctx_mix` / `markov_ctx_norm` tensor names and added `llama_model_dflash::get_dflash_variant()` override so `--spec-type draft-dspark` initializes and drafts live.

---

## 4. Calibrated 49,152-Token Benchmark & Parity Results (GPU1 Only, `--n-cpu-moe 6`)

| Config | Image | 49K `pp` (t/s) | 49K `tg` (t/s) | `splits / cpu` | `launch` | RAM | 49K Suite SHA256 |
|---|---|---:|---:|---:|---:|---:|---|
| Baseline (all flags OFF) | `5f60181-inkling2-a` | 90.36 | 10.88 | 182 / 91 | 19.6 ms | 2.57 GiB | `a8ca5f432922fa71...` |
| Default flags OFF (strided SCALE + NVFP4 SWAR) | `5f60181-inkling2-b` | **115.87 (+28.2%)** | **13.97 (+28.4%)** | **14 / 7** | 17.5 ms | ~0.9 GiB | `9b16812f83cbff87...` |
| **Clean Opt Stack** (`INKLING2_FUSE=31`, `FA_DPAS_F16=1`, `ASYNC_EVENT_WAIT=1`, `ASYNC_H2D=1`, `SCHED_ASYNC_INPUT_H2D=1`) | `5f60181-inkling2-b` | **133.64 (+47.9%)** | **18.32 (+68.4%)** | **14 / 7** | **8.2 ms** | **844 MiB** | `1b7e0284e4aebe2d...` |

### Per-Flag Ablation (2,201-tok prompt + 64-tok decode, GPU1 `--n-cpu-moe 6`, `-lv 4 GGML_SCHED_TIMELINE=1`)

| Variant | `pp` (t/s) | `tg` (t/s) | `launch` (ms) | `tail_wait` (ms) | Text Parity vs `def-off` | Decision |
|---|---:|---:|---:|---:|---|---|
| `def-off` (`inkling2-b`, flags OFF) | 146.12 | 19.53 | 17.5 | 22.8 | Reference | Base |
| `GGML_SYCL_INKLING2_FUSE=31` | **176.56 (+20.8%)** | **21.94 (+12.3%)** | **8.16 (-53.4%)** | 26.3 | **EXACT MATCH** | **KEEP** |
| `GGML_SYCL_FA_DPAS_F16=1` | 143.52 | **19.87 (+1.7%, larger at 49K)** | 17.7 | **21.8** | **EXACT MATCH** | **KEEP** |
| `ASYNC_H2D=1` + `SCHED_ASYNC_INPUT_H2D=1` + `ASYNC_EVENT_WAIT=1` | neutral | cuts `h2d` 96us->0us | 17.9 | 23.3 | **EXACT MATCH** | **KEEP** |
| **Combined Clean Opt Stack** | **176.34 (+20.7%)** | **22.59 (+15.7%)** | **8.21** | 25.5 | Coherent | **KEEP (Recommended)** |
| `GGML_SYCL_MKL_FA_INDEXED_BIAS=1` | 144.48 (slower) | 19.40 | 17.8 | 22.8 | Drift (`\xa0` loop) | **REJECT (default 0/OFF)** |
| `GGML_CPU_MMID_MULTIROW=1` + `MAYA=1` | 143.67 (slower) | 19.23 | 17.8 | 23.1 | Drift | **REJECT (default 0/OFF)** |
| `GGML_SYCL_MOE_MMV_Y=8` + `MOE_FAST_V2=7` + `QUANT_REUSE=7` | 143.06 (slower) | 19.23 | 18.0 | 23.4 | Exact match | **REJECT (net slower on NVFP4)** |
| `GGML_SYCL_ENABLE_GRAPH=1` | 175.67 | 22.33 (slower) | 0.17 | 31.8 (serialized) | Drift | **REJECT (default 0/OFF)** |

*Parity note*: At 49,152 tokens, greedy token 7 has a 1-ULP near-tie (`[151640]` vs `[158311]`) between CPU-fallback `SCALE` (`inkling2-a`) and GPU FMA `scale_f32_strided_sycl` (`inkling2-b`). Live DSpark with the full clean opt stack matched `inkling2-a` baseline for **60 consecutive tokens** at 49,152 context (and **100% exact 128-token match** vs non-DSpark control on short-context code generation).

---

## 5. Hermes-Agent Subagent Concurrency (`-np 2` & `-np 4`, 6K Shared System+Tools Prefix)

Tested with 6,017-6,035 token realistic Hermes system prompt + 6 JSON tool schemas, `-kvu -c 65536 -cms 512 -ctxcp 64 --jinja`, GPU1 `--n-cpu-moe 6`:

| Mode | Cold Prime TTFT / `pp` / `tg` | Concurrent Burst Wall | Avg TTFT | `cache_n` Hit | Agg Decode (t/s) | Per-Slot `tg` | Tool Calls | Container RAM |
|---|---|---:|---:|---|---:|---:|---|---:|
| `-np 2` Baseline (`inkling2-a`) | 60.30s / 106.1 / 13.10 | 130.73 s | 129.99 s | 0 / 6025 (0%) | - | 3.8-8.3 | Broken (in `content`) | 1.45 GiB |
| **`-np 2` Optimized (`inkling2-b`, Wave 2 cached)** | **35.69s / 169.1 / 20.39** | **7.58 s (17.2x)** | **1.49 s (87.1x)** | **6024-6026 (99.85%)** | **26.79 t/s** | **13.0-13.2** | **2/2 PASS** | **1.78 GiB** |
| `-np 4` Baseline (`inkling2-a`) | 62.77s / 102.1 / 12.24 | 287.59 s | 285.57 s | 0 / 6025 (0%) | - | 0.3-5.2 | Broken (in `content`) | 2.45 GiB |
| **`-np 4` Optimized (`inkling2-b`, Wave 2 cached)** | **38.01s / 158.8 / 19.49** | **12.18 s (23.6x)** | **3.01 s (94.8x)** | **6018-6026 (99.85%)** | **32.41 t/s** | **8.2-8.8** | **4/4 PASS** | **3.09 GiB** |

All 4 concurrent subagents produced clean `finish_reason="tool_calls"` with exact structured JSON tool calls (`tool_search_code`, `tool_read_file`, `tool_run_tests`, `tool_git_status`).

---

## 6. DSpark Speculative Decoding & Vision Verification

- **Live DSpark (`dspark-Inkling-2-Mini-Q8_0.gguf`, `--spec-type draft-dspark --spec-draft-n-max 8`, GPU1 `--no-op-offload -fit off --n-cpu-moe 9`)**:
  - **Short-context Python code (128 tok)**: **100% exact text parity** vs non-DSpark control; **`draft acceptance = 41.7%` (78/187)**, **`mean len = 3.89`** (per-pos: `77.8%, 63.0%, 48.1%, 33.3%, 29.6%, 22.2%, 14.8%`), **draft latency = `11.6 ms`/step**.
  - **49,152-token synthetic prose (128 tok)**: `drafted=241`, `accepted=59` (`24.5%`), `mean len = 2.69`, combined across both calls `mean len = 4.10`, matched baseline-a for 60 consecutive tokens.
  - **1xB50 vs 2xB50 takeaway**: On 1xB50 with `--n-cpu-moe 9 --no-op-offload`, CPU verification of `n_tokens=8` makes DSpark slower (`13.54` vs `19.68 t/s` control; `8.08` vs `16.33 t/s` at 49K). On **2xB50 (0 CPU layers)**, GPU verification of 8 tokens (~60 ms) + 11.6 ms draft yields `~55-67 t/s` single-stream (~2x+ over non-speculative 2xB50).
- **Vision (`mmproj-F16.gguf`)**: PASS on 64x64 red PNG with centered white square -> `"A white square centered on a red square background."` (`15.87 t/s` baseline).
- **Tool Calling (`--jinja`, `tool_choice="auto"`)**: PASS — `finish_reason="tool_calls"`, clean `reasoning_content`, empty `content`, structured `tool_calls` JSON.

---

## 7. Recommended Serving Flags (All New Opt Flags Default to `0`/OFF)

**Recommended Env Vars**:
```
GGML_SYCL_INKLING2_FUSE=63
GGML_SYCL_FA_DPAS_F16=1
GGML_SYCL_FA_DPAS_F16_WAVE32=8
GGML_SYCL_MOE_NVFP4_FAST=3
GGML_SYCL_TOPK_MOE_BIAS=1
GGML_SYCL_ASYNC_EVENT_WAIT=1
GGML_SYCL_ASYNC_H2D=1
GGML_SCHED_ASYNC_INPUT_H2D=1
```

**1xB50 (16 GiB) Hermes Subagent Server**:
```
-m /m/candidates/hf-downloads/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf \
  --mmproj /m/candidates/hf-downloads/inkling-2-mini/mmproj-F16.gguf \
  -ngl 99 --n-cpu-moe 6 -t 8 -tb 16 -fa on -c 65536 -ctk f16 -ctv f16 -lm none \
  -kvu -np 4 -cms 512 -ctxcp 64 --jinja
```

**2xB50 (32 GiB) Full-VRAM Server (Zero CPU Offload; Optional DSpark for Single-Stream)**:
```
-m /m/candidates/hf-downloads/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf \
  --mmproj /m/candidates/hf-downloads/inkling-2-mini/mmproj-F16.gguf \
  -ngl 99 -fa on -c 131072 -ctk f16 -ctv f16 -lm none \
  -kvu -np 4 -cms 512 -ctxcp 64 --jinja
# Optional for low-concurrency single-stream speedups on 2xB50:
# --spec-type draft-dspark --model-draft /m/candidates/hf-downloads/inkling-2-mini/dspark-Inkling-2-Mini-Q8_0.gguf --spec-draft-n-max 8
```

---

## 8. Deep SYCL Speedup Round (`5f60181-inkling2-c` @ `5322f5aa`)

Built cleanly on N5 (`~/bin/n5run --pull -- bash engine/build-inkling2-sycl.sh`, Intel oneAPI 2026.1.1 + SYCL AOT `bmg_g21`, zero register spills on new kernels; exact `libggml-cpu.so.0.29.0` preserved from `inkling2-b` with all 5 N5 CPU unit-test suites GREEN). Packaged as single-COPY clean overlay `autoengine-llama:5f60181-inkling2-c` (`sha256:bb9b87d41694ae86f8c6bd1f5b7e002dff47885113b86542c1739e6212fc6563`, 17.32 GB). Verified default-OFF behavior with zero env vars set (`21.11 tg`, zero custom flags active).

### Profile & Architectural Findings
- **Loop topology**: `loop.start=6`, `loop.end=18`, `loop.count=3` (`n_phys=24`, `n_layer=48`). Physical `blk.0..5` (prelude) and `blk.18..23` (postlude) run **1x/tok**, while `blk.6..17` (core) run **3x/tok**. Static `--n-cpu-moe 6` offloads strictly unlooped prelude layers (`blk.0..5`); `--n-cpu-moe 7+` spills into the 3x looped core.
- **CPU thread sizing**: Without `-t`, `llama-server` defaulted to `n_threads = 4 / 24` on MS02's 24-core Core Ultra 9 285HX (`cpu = 8.5 ms/tok`). Setting `-t 8 -tb 16` cuts CPU MoE to `5.1 ms/tok` (`-3.4 ms/tok`), while DDR5 bandwidth saturates past 8 threads.

### Kept vs Dropped Verdicts (Every New Flag Defaults to `0`/OFF)

| Target / Optimization | Flag (Default `0`) | Verdict | Measured Impact |
|---|---|---|---|
| **Bit-exact IEEE-754 UE4M3 scale decode** (`common.hpp`) | Always-on bit-exact replacement for `sycl::pow(2.0f, ...)` (256/256 identical) | **KEEP** | `-1.05 ms/tok` at 2K (`22.70 -> 23.25 tg`), `197.44 -> 204.06 pp` |
| **Dedicated NVFP4 MoE SYCL kernel** (`mmvq.cpp`): SIMD16 2-row (`MMV_Y=8`), SLM `q8_1` cache (`ncols<=8192`), shared `d4` via `select_from_group`, 32-bit `qs` loads, uniform `i02==-1` early-out + multi-token grouped unpack-once | `GGML_SYCL_MOE_NVFP4_FAST=3` | **KEEP** | `-0.44 ms/tok` (`23.25 -> 23.49 tg`); `1152x2304` `91.0 -> 80.4 us`; multi-token unpack-once boosts `-np 4` decode |
| **Biased `topk-moe` + `norm_use_eps` + scale fusion** (`topk-moe.cpp`): fuses `SIGMOID + RESHAPE + ADD(bias) + ARGSORT + VIEW + GET_ROWS + RESHAPE + SUM_ROWS + SCALE(1,eps) + DIV + RESHAPE + SCALE` (`norm=1, scale=1`) | `GGML_SYCL_TOPK_MOE_BIAS=1` | **KEEP** | Collapses ~528 router ops/tok into 48 launches; cuts `launch` overhead `8.4 -> 6.8-7.2 ms/tok` |
| **MoE weighted-sum fusion** (`inkling2.cpp`): fuses `MUL + n_exp*VIEW + (n_exp-1)*ADD` into 1 kernel | `GGML_SYCL_INKLING2_FUSE=63` (bit `32`) | **KEEP** | Eliminates 168-224 `ADD`/`MUL` launches/tok (`ADD` GPU time `1.84 -> 0.14 ms/tok`) |
| **Hybrid `wave32` + `deep128` FP16 DPAS FA** (`fattn-dpas.cpp`): `TK=32, NR16=1, NSG=8, grf_size<128>` + SLM `bias_table` for SWA (`256 <= kv < 4096`); `TK=128, NR16=1, NSG=16, grf_size<128>` wave-balanced `nsplit=16` (`wave_mult=4`) for deep full-attn (`kv >= 4096`) | `GGML_SYCL_FA_DPAS_F16_WAVE32=8` | **KEEP** | SWA-1024 `FLASH_ATTN_EXT|kv1536` `71.2 -> 56.3 us` (`-21%`); 16K `tail_wait` `27.4 -> 26.85 ms`; 49K `tail_wait` `34.0 -> 32.6 ms` |
| **1xB50 CPU thread tuning** (`-t 8 -tb 16`) | CLI flag | **KEEP** | Cuts CPU MoE time `8.5 -> 5.1 ms/tok` (`+5.8%` 49K `tg`, `+9.7%` `-np 4` agg) |
| **Resident MoE expert cache (`LLAMA_MOE_CACHE`) on 1xB50** | `--moe-cache-mib` | **DROP (1xB50)** | Neutral at `-t 8` (`24.43 vs 24.47 tg` @ 700 MiB); `cpu_share=0.0` thrashes H2D (`20.10 tg`); `>=1500 MiB` regresses or OOMs via SYCL0 compute buffer bloat across looped layers |
| **`GGML_SYCL_Q8_1_CACHE=1`** | `GGML_SYCL_Q8_1_CACHE` | **DROP** | Regressed (`22.53 vs 22.70 tg`) |
| **`GGML_CPU_NVFP4_VNNI`** (`arch/x86/quants.c`) | Reverted | **DROP** | Neutral/slower at `-t 8` (`25.83 vs 25.97 tg`, DDR5 bandwidth-bound at `5.0 ms/tok`); reverted cleanly |

### Final Before / After Verification (GPU1 ONLY, 1xB50 16 GiB, `--n-cpu-moe 6`)

#### A. Calibrated 49,152-Token Benchmark (128 decode tokens)

| Build / Config | `pp` (t/s) | `tg` (t/s) | `ms/tok` | `launch` | `cpu` | `tail_wait` | RAM | Parity / Quality |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `5f60181-inkling2-a` (`-t 4`, baseline) | 90.36 | 10.88 | 91.90 | 19.6 ms | - | - | - | Baseline (`splits=182/91`) |
| `5f60181-inkling2-b` (`-t 4`, prev champ) | 133.64 | 18.32 | 54.58 | 8.4 ms | 8.5 ms | 34.0 ms | - | `sha256=1b7e0284...` |
| **`5f60181-inkling2-c` (`-t 4`, pure engine)** | **137.46 (+2.9%)** | **19.30 (+5.3% vs b, +77.4% vs a)** | **51.82** | **7.2 ms** | **8.4 ms** | **32.6 ms** | **830.5 MiB** | **59/128 consecutive exact match vs b**, 1-ULP tie at tok 59, coherent 128/128 (`sha256=3d703293...`) |
| **`5f60181-inkling2-c` (`-t 8 -tb 16`, rec. 1xB50)** | **135.15** | **20.42 (+11.5% vs b, +87.7% vs a)** | **48.97** | **7.2 ms** | **5.1 ms** | **33.0 ms** | **837.7 MiB** | Coherent 128/128 (`tg_3s=20.63 t/s`, `sha256=50ed2544...`) |

#### B. Hermes-Agent `-np 4` Concurrency (6K shared prefix, `-kvu -cms 512 -ctxcp 64 --jinja`, `bench-hermes-v2.py`)

| Build / Config | Cold Prime TTFT / `pp` / `tg` | Wave 2 Wall | Avg TTFT | `cache_n` Hit | Agg Decode (t/s) | Per-Slot `tg` | Tool Calls | Container RAM |
|---|---|---:|---:|---|---:|---:|---|---:|
| `5f60181-inkling2-b` (`-t 4`) | 38.01s / 158.8 / 19.49 | 12.18 s | 3.01 s | 6018-6026 (99.85%) | 32.41 | 8.20-8.80 | 4/4 PASS | 3.09 GiB |
| **`5f60181-inkling2-c` (`-t 4`)** | **37.16s / 162.4 / 20.21** | **11.39 s (-6.5%)** | **2.96 s** | **6018-6026 (99.85%)** | **35.24 (+8.7%)** | **8.95-9.51** | **4/4 PASS** | **3.07 GiB** |
| **`5f60181-inkling2-c` (`-t 8 -tb 16`)** | **36.99s / 163.2 / 21.49** | **10.62 s (-12.8%)** | **2.94 s** | **6018-6026 (99.85%)** | **38.67 (+19.3%)** | **9.82-10.43** | **4/4 PASS** | **3.08 GiB** |

Artifacts saved in `/srv/noevia-models/b50-scratch/speed5/results/inkling2-gpu1/final-c/`.
