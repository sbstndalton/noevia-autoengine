# Production Rollout Plan — `noevia-inference-llama-1` (`speed-ideas-5`)

**Author:** B50 Engine Agent (Gemini 4 Neon)  
**Date:** 2026-11-25  
**Target host:** MS02 (2x Intel Arc Pro B50 16 GiB, 64 GiB RAM)  
**Target container:** `noevia-inference-llama-1` (port `8080`, router mode, one chat model loaded at a time)  
**Maintenance window rule:** Give **>= 1 h notice** via the B50 manager before any cutover. **Never** run a cutover or maintenance window during **09:00–09:30Z**.

---

## 1. Current Production Baseline vs Proposed Image

| Field | Current Production | Proposed Cutover |
|---|---|---|
| Image tag | `autoengine-llama:5f60181-master` | `autoengine-llama:5f60181-speed-r5-ap` (branch `speed-ideas-5`, built on N5) |
| Server mode | Router (`--models-preset models.ini`, `--models-max 1`, `--metrics`, port `8080`) | Unchanged (router mode, `--models-max 1`, `--metrics`, port `8080`) |
| KV cache | `f16` KV (`--kv-offload`), never quantised | `f16` KV (`-ctk f16 -ctv f16 -ctkd f16 -ctvd f16`), never quantised |
| GPU offload / fit | `--n-gpu-layers auto --fit on --fit-target 1024`, threads `8/16` | Champion per-model fit/split below; GPU0 peak <= `15,361 MiB` (< `15,500 MiB` cap) |
| Exactness | Greedy exact | Exact-parity kernels only (zero lossy defaults); 233K needle recall PASS (`10/10` 27B, `9/10` Flash-Next) |
| Measured gains (`>=49K`, `f16` KV) | Master baseline | **27B:** `485 pp / 29.1 tg @ 49K`, **`277 pp / 16.24 tg @ 194K`** (+50% vs `26f`, 3.87x vs `h6`) <br> **Flash-Next:** `177–194 pp / 28.93 tg med (mean 29.70, peak 32.51) @ 49K` (`32a`, `rows=5 wall 99.82 ms`, `med 99.38 ms`, `gpu_wait 48.11 ms`), `145 pp / 26.0 tg @ 233K` |

---

## 2. Exact Flags & Environment Diff

### 2.1 Global Container Environment (add to `prod.conf` / container env)
Common safe defaults (all exact, zero lossy flags):
```bash
OMP_WAIT_POLICY=active
GGML_SCHED_TIMELINE=0
GGML_SYCL_ASYNC_EVENT_WAIT=1
GGML_SYCL_ASYNC_H2D=1
GGML_SYCL_FA_DPAS_F16=1
GGML_SYCL_FA_SHRINK_SCRATCH=1
GGML_SYCL_GDN_COLS=0
LLAMA_MTP_DRAFT_VOCAB=98304
AE_LOAD_TIMING=1
```
**Concurrency / anti-stall controls (vLLM-style, exact):**
```bash
LLAMA_PREFILL_CHUNK_WHILE_DECODE=512
LLAMA_PREFILL_DECODE_TIMESLICE=2
LLAMA_PREFILL_SHORT_FIRST=1
LLAMA_COMMON_VERIFY_WIDTH=1
GGML_SYCL_MMID_MMVQ_MAX_TOKENS=16
GGML_SYCL_SPARSE_FA_MAX_ROWS=16
```
*(Measured in `28b`/`28d`: Flash-Next `np=2` stall gap `9.55 s -> 4.18 s` (-56%), classifier during 51K prefill `234 s -> 36.9 s` (6.3x); 27B `np=2` stall gap `1.66 s` (`p95 1.458 s`), `np=4` 214.8K PASS. Cap Flash-Next at `parallel = 2` since `np=4` OOMs SYCL1 draft buffer.)*

### 2.2 Model A — Qwen3.8 Flash-Next (`IQ3_XXS`, 262K `f16` KV)
**Additional container env (Flash-Next champion block):**
```bash
GGML_SYCL_SPARSE_FA=1
GGML_SYCL_SPARSE_FA_FAST=1
GGML_SYCL_TOP_K_MASK=1
GGML_SYCL_BF16_NCOLS=3
GGML_SYCL_IQ4_REORDER=1
GGML_SYCL_QUANT_REUSE=7
GGML_SYCL_MMID_Q2_0=1
GGML_CPU_MMID_MULTIROW=1
GGML_CPU_MMID_MAYA=1
GGML_CPU_MMID_GLU_FUSED=0
GGML_SYCL_INDEXER_DPAS=1
GGML_SYCL_INDEXER_TILED=0
GGML_SYCL_MOE_IQ3_SLM=1
GGML_SYCL_MOE_IQ_SLM=1
GGML_SYCL_MOE_MMV_Y=8
GGML_SYCL_MOE_FAST_V2=7
LLAMA_MOE_CACHE_SEED=/m/b50-scratch/speed5/flashnext-0300-hot.tsv
LLAMA_MOE_CACHE_DEV_MIB=7400,3800
LLAMA_MOE_CACHE_PIN_FRAC=0.60
LLAMA_MOE_CACHE_NEG_SLOT=1
LLAMA_MOE_CACHE_SORT_SEED=1
LLAMA_MOE_CACHE_ADAPT_EVERY=8
LLAMA_MOE_CACHE_ADAPT_SWAPS=0
LLAMA_MOE_CACHE_ADAPT_GAIN=1.25
LLAMA_MOE_CACHE_PREFETCH=1
```
**`models.ini` preset diff (Flash-Next):**
```ini
split-mode = layer
tensor-split = 50,50
fit = on
fit-target = 1240,1024
ctx-size = 262144
kv-unified = true
parallel = 2
cache-type-k = f16
cache-type-v = f16
cache-type-k-draft = f16
cache-type-v-draft = f16
cpu-moe = true
moe-cache-mib = 11200
moe-cache-cpu-share = 1.0
batch-size = 2048
ubatch-size = 1024
threads = 8
threads-batch = 16
load-mode = mmap
spec-type = draft-mtp
spec-draft-n-max = 4
spec-draft-p-min = 0.5
spec-draft-n-ubatch = 64
model-draft = /models/candidates/hf-downloads/qwen3.8-flash-next/MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf
```
*(Peak GPU0 VRAM: `14,722 MiB`, verified in `30c`/`31b`/`32a`.)*

### 2.3 Model B — Qwen3.8-27B (`UD-Q4_K_XL`, 262K `f16` Split-KV)
**Additional container env (27B champion block):**
```bash
GGML_SYCL_ZERO_PADDING_KERNEL=1
GGML_SYCL_DEV2DEV_MEMCPY=2
SYCL_ENABLE_DEFAULT_CONTEXTS=0
GGML_SYCL_IQ4NL_NCOLS=1
GGML_SYCL_IQ4_REORDER=1
GGML_SYCL_REORDER_IQ4_GLU=1
GGML_SYCL_XCHG_CHUNKS=4
GGML_SYCL_DNN_DETERMINISTIC=1
LLAMA_QWEN35_ALIGN_PREFILL_FFN=1
GGML_SYCL_XMX_FIXED_DECODE_TILE=1
GGML_SYCL_ALIGN_PLAIN_GLU=1
GGML_SYCL_ALIGN_FFN_DECODE=1
GGML_SYCL_B50LINK=3
GGML_SYCL_FA_DPAS_VERIFY_PLAN=2
GGML_SYCL_FA_DPAS_SHARED_KV=2
GGML_SYCL_FA_ONEDNN_NOSYNC=1
LLAMA_QWEN35_MTP_KV_ONLY=1
LLAMA_KV_HOST_LAYERS=0
LLAMA_KV_HOST_GPU_PREFILL=1
LLAMA_KV_HOST_GPU_TILE=4096
LLAMA_KV_HOST_HUGEPAGE=1
LLAMA_KV_SPLIT_HOT_CELLS=176128
GGML_CPU_FA_F16_GROUPED_DECODE=1
GGML_CPU_FA_F16_FAST_DECODE=1
GGML_CPU_FA_F16_CHUNK_TOK=1024
```
**`models.ini` preset diff (27B):**
```ini
split-mode = tensor
tensor-split = 14255,14255
fit = on
fit-target = 1240,1024
ctx-size = 262144
kv-unified = true
parallel = 2
cache-type-k = f16
cache-type-v = f16
cache-type-k-draft = f16
cache-type-v-draft = f16
batch-size = 1024
ubatch-size = 512
threads = 16
threads-batch = 16
spec-type = draft-mtp
spec-draft-n-max = 2
spec-draft-n-ubatch = 24
```
*(Peak GPU0 VRAM: `15,361 MiB` @ `HOT_CELLS=176128`, safely under `15,500 MiB` cap; if extra headroom is needed, drop `LLAMA_KV_SPLIT_HOT_CELLS` to `172032` for `15,221 MiB`.)*

### 2.4 Optional Cold-Load Preload (`r2-preload`)
Ported `cachectl preload --no-repack` cuts cold load from `15.3 -> 8.55 s` (27B) and `12.35 -> 3.65 s` (Flash-Next) with `AE_LOAD_HYGIENE=1`. Enable in the launcher wrapper after verifying `AE_LOAD_TIMING=1` logs.

---

## 3. Rollout & Rollback Procedure

1. **Pre-cutover (>= 1 h notice via manager, outside 09:00–09:30Z):**
   - Confirm `autoengine-llama:5f60181-speed-r5-ap` is present on MS02 and `evals/queue/PAUSE` is set during the cutover window so no eval job contends for GPU0.
   - Back up current `prod.conf` and `models.ini` (timestamped copy).
2. **Switch:**
   - Update `prod.conf` image tag to `autoengine-llama:5f60181-speed-r5-ap` and apply the champion env/preset diff via atomic `new-file + mv`.
   - Restart `noevia-inference-llama-1` via `engine1.sh prod.conf up` (or deploy command) and wait for `GET /health` -> `{"status":"ok"}`.
3. **Rollback (single command, < 20 s):**
   ```bash
   engine1.sh prod.conf rollback
   ```
   Restores `autoengine-llama:5f60181-master` and the prior `prod.conf` / `models.ini`, then verifies `GET /health` == `ok` and GPU0 VRAM within baseline.

---

## 4. Mandatory Post-Cutover Smoke Tests (run before clearing watch)

1. **49K prompt test:** Send a `>= 49,152`-token prompt (`temperature=0`, `n_predict=128`) to the active chat model; verify HTTP 200, non-empty coherent output, `pp`/`tg` within 10% of champion (`>= 25 tg` Flash-Next, `>= 26 tg` 27B), and GPU0 VRAM `<= 15,500 MiB`.
2. **Decision / classifier call DURING a 49K prefill (1.5 s deadline):** Start a 49K prefill on slot 0; 5 s later, send a short (< 512 tok) decision/classifier completion (`n_predict=8`, `temperature=0`) on slot 1 and assert **total response latency <= 1.5 s** (verifies time-sliced prefill/decode + unified KV).
3. **Diary answer:** Run one standard Noevia Diary prompt against port `8080`; verify coherent grounded answer, valid formatting, and normal TTFT/decode speed.
4. **Tool turn:** Send a `--jinja` chat-completion request with tool definitions; verify valid JSON tool-call arguments and `finish_reason == "tool_calls"`.

---

## 5. Auto-Rollback Criteria & Short Watch

**Trigger immediate `engine1.sh prod.conf rollback` if ANY of the following occurs:**
- Container exits/restarts or `/health` fails for `> 30 s`.
- GPU0 VRAM exceeds `15,500 MiB` (or Level Zero / SYCL allocation error in `docker logs`).
- Classifier/decision call during prefill misses the `1.5 s` deadline **twice consecutively**.
- Decode throughput drops `> 15%` below champion baseline on a quiet host, or any NaN / empty / malformed tool-call output appears.

**Short watch (30 min post-cutover):**
- Poll `/health` and `/metrics` every 60 s (`llamacpp:kv_cache_usage_ratio`, `llamacpp:requests_processing`, `llamacpp:prompt_tokens_seconds`, `llamacpp:predicted_tokens_seconds`).
- Watch `xpu-smi` / GPU0 VRAM and `docker logs --tail 50 noevia-inference-llama-1` for any `GGML_ASSERT`, `SYCL`, or `moe_cache` warnings.
- Clear `evals/queue/PAUSE` only after all 4 smoke tests pass and 30 min watch is green.
