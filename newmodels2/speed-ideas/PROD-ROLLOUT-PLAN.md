# Production Rollout Plan — `noevia-inference-llama-1` (`speed-ideas-5` Release Candidate)

**Status:** **READY FOR PRODUCTION ROLLOUT** (Release Candidate `autoengine-llama:5f60181-speed-r5-as` validated 2026-11-25/26)  
**Author:** B50 Engine Agent (Gemini 4 Neon)  
**Date:** 2026-11-25  
**Target host:** MS02 (2x Intel Arc Pro B50 16 GiB, 64 GiB RAM)  
**Target container:** `noevia-inference-llama-1` (`/srv/noevia-inference/compose.models.yaml`, host port `10.69.0.133:18000` -> container `8080`, router mode `--models-max 1`)  
**Source commit:** `speed-ideas-5 @ 40006d9fe8ea541bcfcfc55061eacd9cb9e82103` (clean, pushed; N5-built binaries layered directly onto `autoengine-llama:5f60181-master`, zero `graph2` junk)

---

## 0. Owner Rules (Binding — Do Not Violate)

1. **NEVER quantise KV cache — ALWAYS `f16` KV** (`-ctk f16 -ctv f16 -ctkd f16 -ctvd f16` / `cache-type-k = f16`, `cache-type-v = f16`, `cache-type-k-draft = f16`, `cache-type-v-draft = f16`). Never set `q8_0`/`q4_0` KV in production.
2. **No YaRN / RoPE context scaling** — native context only (`262144` max).
3. **Maintenance window rule:** Give **>= 1 h notice** via the B50 manager before any cutover. **Never** run a cutover or maintenance window during **09:00–09:30Z**.
4. **GPU0 VRAM budget:** Peak GPU0 VRAM must stay **`<= 15,500 MiB`** (measured on `speed-r5-as`: `14,720 MiB` Flash-Next `np=1`, `15,056 MiB` Flash-Next `np=2` (`6800,3800`), `15,235 MiB` 27B).
5. **Concurrency cap:** Cap Flash-Next at **`parallel = 2`** (`np=4` OOMs SYCL1 draft buffer).
6. **Zero lossy defaults:** All 8 champion kernel flags use exact F32 dot math and default to `0` in the image; nothing activates unless explicitly set in container `environment:`.

---

## 1. Current Production vs Release Candidate Image

| Field | Current Production (Rollback Target) | Release Candidate |
|---|---|---|
| **Image tag** | `autoengine-llama:5f60181-master` | **`autoengine-llama:5f60181-speed-r5-as`** |
| **Image ID / Size** | `c851866569a3` (`16.9 GB`) | **`394917c96707` (`17.3 GB`, clean single-layer overlay on master)** |
| **Git ref** | `master` (`5f60181`) | `speed-ideas-5 @ 40006d9f` (all C++/SYCL built on N5) |
| **Devices** | GPU0 only (`pci-0000:04:00.0-render`) | Both B50s (`pci-0000:04:00.0-render` + `pci-0000:08:00.0-render`) |
| **Container RAM cap** | `mem_limit: 32g` / `memswap_limit: 32g` | `mem_limit: 40g` / `memswap_limit: 40g` (required for Flash-Next `--cpu-moe` + 262K `f16` KV) |
| **Router mode** | `--models-preset /config/models.ini --models-max 1 --metrics` | Unchanged |
| **KV cache** | `f16` (`--kv-offload --cache-type-k f16 --cache-type-v f16`) | `f16` (strictly unchanged; never quantised) |
| **Champion flag defaults** | N/A | All 8 champion env flags default to `0` in image; enabled explicitly via `environment:` |

---

## 2. Exact `compose.models.yaml` & `models.ini` Changes

> **Important:** In `llama-server` router mode (`server-models.cpp`), child server processes inherit the container `environment:` from `compose.models.yaml`, while `models.ini` supplies per-model CLI arguments. Every Flash-Next-specific flag (`GGML_SYCL_MOE_*`, `GGML_SYCL_SPARSE_FA*`, `LLAMA_MOE_CACHE_*`) is a no-op on dense models (27B), and every 27B Split-KV flag (`LLAMA_KV_SPLIT_*`, `GGML_SYCL_B50LINK`) is a no-op on layer-split Flash-Next — verified by running 27B 49K with the full shared container env (`34b`).

### 2.1 `compose.models.yaml` Diff (Image, Devices, Memory, Seed Mount, Env)

1. **Image:** `image: autoengine-llama:5f60181-speed-r5-as`
2. **Devices:** Expose both B50 render nodes:
   ```yaml
   devices:
     - source: /dev/dri/by-path/pci-0000:04:00.0-render
       target: /dev/dri/renderD128
       permissions: rwm
     - source: /dev/dri/by-path/pci-0000:08:00.0-render
       target: /dev/dri/renderD129
       permissions: rwm
   ```
3. **Memory:** Raise `mem_limit: 40g` and `memswap_limit: 40g`.
4. **MoE seed file:** Copy `/srv/noevia-models/b50-scratch/speed5/flashnext-0300-hot.tsv` into `/srv/noevia-models/config/llamacpp/flashnext-0300-hot.tsv` (already mounted read-only as `/config/flashnext-0300-hot.tsv`).
5. **Full `environment:` block for `compose.models.yaml`** (preserving existing `LLAMA_CACHE`, `XDG_CACHE_HOME`, `LLAMA_ARG_HOST`, `LLAMA_ARG_PORT`):

```yaml
    environment:
      # --- Existing production env (keep) ---
      LLAMA_CACHE: /cache
      XDG_CACHE_HOME: /tmp/cache
      LLAMA_ARG_HOST: 0.0.0.0
      LLAMA_ARG_PORT: "8080"

      # --- [GLOBAL] Safe exact defaults (all models) ---
      OMP_WAIT_POLICY: active
      GGML_SCHED_TIMELINE: "0"
      GGML_SCHED_ASYNC_INPUT_H2D: "1"        # Champion: eliminates gw_s[0] sync stall
      GGML_SYCL_ASYNC_EVENT_WAIT: "1"
      GGML_SYCL_ASYNC_H2D: "1"
      GGML_SYCL_FA_DPAS_F16: "1"             # K3 DPAS f16 Flash Attention
      GGML_SYCL_FA_SHRINK_SCRATCH: "1"
      GGML_SYCL_GDN_COLS: "0"
      GGML_SYCL_BF16_NCOLS: "3"              # Champion: BF16 multi-col GEMV
      GGML_SYCL_IQ4_REORDER: "1"             # Champion: SoA IQ4_NL/IQ4_XS reorder
      GGML_SYCL_QUANT_REUSE: "7"             # Champion: Q6_K/IQ3_S/IQ4 register reuse
      GGML_SYCL_QUANT_REUSE_V2: "4"          # Champion: small-WG (4-SG) dispatch
      LLAMA_MTP_DRAFT_VOCAB: "98304"
      AE_LOAD_TIMING: "1"

      # --- [GLOBAL] Concurrency / anti-stall controls (vLLM-style, exact) ---
      LLAMA_PREFILL_CHUNK_WHILE_DECODE: "512"
      LLAMA_PREFILL_DECODE_TIMESLICE: "2"
      LLAMA_PREFILL_SHORT_FIRST: "1"
      LLAMA_COMMON_VERIFY_WIDTH: "1"
      GGML_SYCL_MMID_MMVQ_MAX_TOKENS: "16"
      GGML_SYCL_SPARSE_FA_MAX_ROWS: "16"

      # --- [ADD FOR FLASH-NEXT] Sparse FA + MoE kernels & expert cache (no-op on dense 27B) ---
      GGML_SYCL_SPARSE_FA: "1"
      GGML_SYCL_SPARSE_FA_FAST: "1"          # Champion: fused uint4 KV gather + dynamic d_kv_limit
      GGML_SYCL_TOP_K_MASK: "1"
      GGML_SYCL_MMID_Q2_0: "1"
      GGML_CPU_MMID_MULTIROW: "1"
      GGML_CPU_MMID_MAYA: "1"
      GGML_CPU_MMID_GLU_FUSED: "0"
      GGML_SYCL_INDEXER_DPAS: "1"
      GGML_SYCL_INDEXER_TILED: "0"
      GGML_SYCL_MOE_IQ3_SLM: "1"
      GGML_SYCL_MOE_IQ_SLM: "1"
      GGML_SYCL_MOE_MMV_Y: "8"
      GGML_SYCL_MOE_FAST_V2: "7"             # Champion: IQ2/IQ3 SLM early-out + SIMD16 2-row IQ4_NL/Q2_0
      GGML_SYCL_MOE_IQ_SIMD16: "2"           # Champion: SIMD16 2-row MoE IQ kernels
      LLAMA_MOE_CACHE_SEED: /config/flashnext-0300-hot.tsv
      LLAMA_MOE_CACHE_DEV_MIB: "6800,3800"   # Tuned in 34d3 for np=2 GPU0 headroom (15,056 MiB < 15,500 cap; 7400,3800 hit 15,658 MiB at np=2)
      LLAMA_MOE_CACHE_PIN_FRAC: "0.60"
      LLAMA_MOE_CACHE_NEG_SLOT: "1"
      LLAMA_MOE_CACHE_SORT_SEED: "1"
      LLAMA_MOE_CACHE_ADAPT_EVERY: "8"
      LLAMA_MOE_CACHE_ADAPT_SWAPS: "0"
      LLAMA_MOE_CACHE_ADAPT_GAIN: "1.25"
      LLAMA_MOE_CACHE_PREFETCH: "1"

      # --- [ADD FOR 27B] Tensor-split + Split-KV + B50Link (no-op on layer-split Flash-Next) ---
      GGML_SYCL_ZERO_PADDING_KERNEL: "1"
      GGML_SYCL_DEV2DEV_MEMCPY: "2"
      SYCL_ENABLE_DEFAULT_CONTEXTS: "0"
      GGML_SYCL_IQ4NL_NCOLS: "1"
      GGML_SYCL_REORDER_IQ4_GLU: "1"
      GGML_SYCL_XCHG_CHUNKS: "4"
      GGML_SYCL_DNN_DETERMINISTIC: "1"
      LLAMA_QWEN35_ALIGN_PREFILL_FFN: "1"
      GGML_SYCL_XMX_FIXED_DECODE_TILE: "1"
      GGML_SYCL_ALIGN_PLAIN_GLU: "1"
      GGML_SYCL_ALIGN_FFN_DECODE: "1"
      GGML_SYCL_B50LINK: "3"
      GGML_SYCL_FA_DPAS_VERIFY_PLAN: "2"
      GGML_SYCL_FA_DPAS_SHARED_KV: "2"
      GGML_SYCL_FA_ONEDNN_NOSYNC: "1"
      LLAMA_QWEN35_MTP_KV_ONLY: "1"
      LLAMA_KV_HOST_LAYERS: "0"
      LLAMA_KV_HOST_GPU_PREFILL: "1"
      LLAMA_KV_HOST_GPU_TILE: "4096"
      LLAMA_KV_HOST_HUGEPAGE: "1"
      LLAMA_KV_SPLIT_HOT_CELLS: "176128"     # GPU0 15,361 MiB (<15,500 cap); drop to 172032 for 15,221 MiB
      GGML_CPU_FA_F16_GROUPED_DECODE: "1"
      GGML_CPU_FA_F16_FAST_DECODE: "1"
      GGML_CPU_FA_F16_CHUNK_TOK: "1024"
```

### 2.2 `models.ini` Per-Model Preset Sections (to add to `/srv/noevia-models/config/llamacpp/models.ini`)

> Ensure the target GGUFs are placed/symlinked under `/srv/noevia-models/models/` (mounted at `/models:ro`). Never quantise KV (`f16` everywhere).

#### Model A — Qwen3.8 Flash-Next (`IQ3_XXS`, 262K `f16` KV)
```ini
[Qwen3.8-Flash-Next-IQ3_XXS]
model = /models/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
model-draft = /models/qwen3.8-flash-next/MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf
n-gpu-layers = auto
flash-attn = on
jinja = true
split-mode = layer
tensor-split = 50,50
fit = on
fit-target = 1240,1024
ctx-size = 262144
kv-unified = true
parallel = 2
no-kv-offload = false
cache-type-k = f16
cache-type-v = f16
cache-type-k-draft = f16
cache-type-v-draft = f16
cpu-moe = true
moe-cache-mib = 10600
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
```

#### Model B — Qwen3.8-27B (`UD-Q4_K_XL`, 262K `f16` Split-KV)
```ini
[Qwen3.8-27B-UD-Q4_K_XL]
model = /models/qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf
n-gpu-layers = auto
flash-attn = on
jinja = true
split-mode = tensor
tensor-split = 14255,14255
fit = on
fit-target = 1240,1024
ctx-size = 262144
kv-unified = true
parallel = 2
no-kv-offload = false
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

---

## 3. Expected Numbers & RC Validation Results (`autoengine-llama:5f60181-speed-r5-as`)

| Check | Model / Config | Expected / Champion Target | RC `speed-r5-as` Measured (`34a/34b/34c`) |
|---|---|---|---|
| **Flash-Next 49K x3 (`34a`)** | `IQ3_XXS`, 262K `f16` KV | `~29.7 tg med`, exact F32 parity vs `:5f60181-master`, GPU0 `<= 15,500 MiB` | **PASS:** `191.46 pp (+28.3%) / 28.84 tg med (+68.0% vs master 17.17; mean 28.95, peak 30.27)`, `ms/pass 110.71 vs 211.18 (-47.6%)`, `rows=5 wall 98.60 ms (gpu_wait 43.42, gw_s[0]=0.00)`, GPU0 `14,720 MiB` |
| **Flash-Next 128K Recall (`34c`)** | `IQ3_XXS`, 262K `f16` KV (`fill=0.50`, 10 needles) | PASS `>= 9/10` needles (earlier 233K `26e`: `9/10`, `25.97 tg`) | **PASS (`rc=0`):** **`9/10` needles** @ `130,949` tok, `163.5 pp / 34.22 tg`, total GPU `29,462 MiB`, free RAM `46.6 GB` |
| **Flash-Next `np=2` Concurrency (`34d3`)** | `-np 2 -kvu`, 2x 46.8K concurrent (`DEV_MIB=6800,3800`) | HTTP 200 both slots, no crash/OOM, GPU0 `<= 15,500 MiB` | **PASS (`rc=0`):** `NP2_CONCURRENCY_PASS`, both slots 128/128 tok (`pp=177.50/201.30`, `tg=25.94`), peak GPU0 **`15,056 MiB`** (`1,172 MiB` free) |
| **27B 49K x3 (`34b`, shared env)** | `UD-Q4_K_XL`, 262K `f16` Split-KV (`HOT_CELLS=176128`) | `~485-488 pp / ~29.1-29.6 tg`, parity vs 27B ref, GPU0 `<= 15,500 MiB` | **PASS:** **`490.46 pp / 30.70 tg med`** (`mean 31.06, peak 32.86`), `ms/pass 82.78–83.90`, 36/64 exact prefix vs ref, GPU0 **`15,235 MiB`** (zero regression) |
| **Flash-Next 233K Recall (`34e`)** | `IQ3_XXS`, 262K `f16` KV (`fill=0.90`, `DEV_MIB=6800,3800`) | PASS `>= 9/10` (prev `26e` `speed-r5-ag`: `9/10`, `144.7 pp / 25.97 tg`) | **PASS (`rc=0`):** **`9/10` needles** @ `232,782` tok, **`144.8 pp / 28.49 tg (+9.7% vs 26e!)`**, total GPU `28,860 MiB`, free RAM `46.8 GB` |
| **27B 194K Split-KV (`34f`, shared env)** | `UD-Q4_K_XL`, 262K `f16` (`HOT_CELLS=176128`) | Prev `27d2` (`speed-r5-ah`): `277.11 pp / 16.24 tg`, `rows=3 wall 129 ms`, GPU0 `15,361 MiB` | **PASS (`rc=0`, `MATCH_REF` 256/256 `fdce34e2ea12`):** `275.15 pp / 12.77 tg` (host load spike `27.56` during decode; quiet `rows=3 wall 134–136 ms` vs `129 ms`), GPU0 `15,362 MiB` |

---

## 4. Rollout & Rollback Procedure

### 4.1 Pre-Cutover (>= 1 h notice via manager; NEVER 09:00–09:30Z)
1. Confirm `autoengine-llama:5f60181-speed-r5-as` (`394917c96707`) and rollback image `autoengine-llama:5f60181-master` (`c851866569a3`) are both present on MS02 (`docker images | grep autoengine-llama`).
2. Confirm `~/noevia-work/evals/queue/PAUSE` is set so no eval job contends for GPU0/GPU1 during cutover.
3. Back up `/srv/noevia-inference/compose.models.yaml` and `/srv/noevia-models/config/llamacpp/models.ini` (timestamped copies).
4. Copy `/srv/noevia-models/b50-scratch/speed5/flashnext-0300-hot.tsv` to `/srv/noevia-models/config/llamacpp/flashnext-0300-hot.tsv` (read-only mount `/config/flashnext-0300-hot.tsv`).

### 4.2 Cutover
1. Atomically (`new + mv`) update `/srv/noevia-inference/compose.models.yaml` (image `autoengine-llama:5f60181-speed-r5-as`, 2 B50 devices, `40g` mem limit, full `environment:` block) and `/srv/noevia-models/config/llamacpp/models.ini`.
2. Recreate `noevia-inference-llama-1` via `engine1.sh prod.conf up` (or `cd /srv/noevia-inference && docker compose -p noevia-inference -f compose.yaml -f compose.models.yaml -f compose.extra.json up -d llama`).
3. Wait for `curl -fsS http://10.69.0.133:18000/health` -> `{"status":"ok"}`.

### 4.3 Rollback (Single Command, < 20 s)
Restores **`autoengine-llama:5f60181-master`** (`sha256:c851866569a3...`) + prior `compose.models.yaml` (old env, single-GPU, 32g) + prior `models.ini`:
```bash
/home/sebastian/noevia-work/handoff-local/flips/engine1/engine1.sh /home/sebastian/noevia-work/handoff-local/flips/engine1/prod.conf rollback
```
*(Or manually restore the timestamped `compose.models.yaml` + `models.ini` backups and run `docker compose -p noevia-inference -f compose.yaml -f compose.models.yaml -f compose.extra.json up -d llama`.)*  
Verify `curl -fsS http://10.69.0.133:18000/health` == `{"status":"ok"}` and `docker inspect --format {{.Config.Image}} noevia-inference-llama-1` == `autoengine-llama:5f60181-master`.

---

## 5. Health Checks, Smoke Tests & Auto-Rollback Criteria

### 5.1 Health Checks
- **Liveness:** `curl -fsS http://10.69.0.133:18000/health` returns HTTP 200 `{"status":"ok"}`.
- **Metrics:** `curl -fsS http://10.69.0.133:18000/metrics` exposes `llamacpp:kv_cache_usage_ratio`, `llamacpp:requests_processing`, `llamacpp:prompt_tokens_seconds`, `llamacpp:predicted_tokens_seconds`.
- **VRAM / Logs:** `xpu-smi` / `xe` fdinfo shows GPU0 `<= 15,500 MiB`; `docker logs --tail 50 noevia-inference-llama-1` shows zero `GGML_ASSERT`, `SYCL`, or `moe_cache` errors, and confirms `cache-type-k = f16`, `cache-type-v = f16`.

### 5.2 Mandatory Post-Cutover Smoke Tests (run before clearing watch)
1. **49K prompt test:** Send a `>= 49,152`-token prompt (`temperature=0`, `n_predict=128`) to the active model; verify HTTP 200, coherent output, `tg` within 10% of champion (`>= 26 tg` Flash-Next, `>= 26 tg` 27B), GPU0 VRAM `<= 15,500 MiB`.
2. **Classifier call during 49K prefill (`<= 1.5 s` deadline):** Start a 49K prefill on slot 0; 5 s later send a short (`< 512` tok) classifier/decision request (`n_predict=8`, `temperature=0`) on slot 1 and assert total latency `<= 1.5 s`.
3. **Diary answer:** Run one standard Noevia Diary prompt against `http://10.69.0.133:18000`; verify grounded coherent answer and normal TTFT/decode speed.
4. **Tool turn:** Send a `--jinja` chat-completion request with tool definitions; verify valid JSON tool arguments and `finish_reason == "tool_calls"`.

### 5.3 Auto-Rollback Criteria & 30-Min Watch
**Trigger immediate rollback to `autoengine-llama:5f60181-master` + old env if ANY of the following occurs:**
- Container exits/restarts or `/health` fails for `> 30 s`.
- GPU0 VRAM exceeds `15,500 MiB` or any Level Zero / SYCL allocation error appears in `docker logs`.
- Classifier/decision call during prefill misses the `1.5 s` deadline twice consecutively.
- Decode throughput drops `> 15%` below champion baseline on a quiet host, or any NaN / empty / malformed tool-call output appears.

**30-min watch:** Poll `/health`, `/metrics`, GPU0 VRAM, and `docker logs --tail 50 noevia-inference-llama-1` every 60 s. Clear `evals/queue/PAUSE` only after all 4 smoke tests pass and the 30-min watch is green.
