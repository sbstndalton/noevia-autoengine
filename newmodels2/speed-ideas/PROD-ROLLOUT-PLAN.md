# Production Rollout Plan v2 — `noevia-inference-llama-1` (`speed-ideas-5`)

**Status:** **STAGED PLAN v2 — STEP A GATES PASSED ON RC2 (`speed-r5-au`); READY FOR OVERSEER OPUS + NEON DELTA RE-REVIEW**  
**Author:** B50 Release Engineer (Neon)  
**Date:** 2026-11-26  
**Target host:** MS02 (2x Intel Arc Pro B50 16 GiB, 61 GiB physical RAM / 64 GiB nominal)  
**Target container:** `noevia-inference-llama-1` (`/srv/noevia-inference/compose.models.yaml`, `10.69.0.133:18000` -> `8080`, router mode `--models-preset /config/models.ini --models-max 1 --metrics`; intentionally `Exited (0)` between manager windows)  
**Current production (`OLD`):** `autoengine-llama:5f60181-master` (`sha256:c851866569a380f29e715d398bc413fff59dc7c0c38622b0a4c3ccbd449c18a2`, `16.9 GB`)  
**Evaluated RC2 (`NEW`):** `autoengine-llama:5f60181-speed-r5-au` (`sha256:73ebd793bbc17d0ee76e3a840366ef78a0de4671ed7445bab009255fad300dd9`, `17.3 GB`, `18` total layers = `12` master base + `6` overlay layers [not 1], clean N5 build from `speed-ideas-5 @ 1d2ea18b` using Intel oneAPI `icx`/`icpx` 2026.1 + `libiomp5`/`libsvml`/`libimf` matching `5f60181-master`; zero `graph2`/scratch junk; includes `35a` `GGML_CPU_FA_F16_FAST_V2`, default `0`). **Label note:** both `5f60181-master` and `5f60181-speed-r5-au` carry the same inherited label `b50.commit=59945a57a9812d6d987e386ad58f7cfc058f4b62`; **only the image digest (`sha256:c8518665...` vs `sha256:73ebd793...`) distinguishes them**.  
**Rollback & apply kit:** `/home/sebastian/noevia-work/handoff-local/flips/engine2-speed-r5-au/`

> **STEP A BLOCKER RESOLVED & VERIFIED ON RC2 (`36a`/`36b`/`36c2`, 2026-11-26):**  
> 1. **Full Default-OFF Audit Fix (`ddca0d27`):** Flipped `GGML_CPU_MMID_GLU_FUSED` (from `ecc46521`, root cause of `35d` `Qwen3.6-35B` CPU NaN logits) and **12 additional** custom flags/defaults added since `5f60181-master` (13 total) to default `0`/OFF (or exact `5f60181` baseline). Full audit table in Section 3.4.  
> 2. **Intel oneAPI ABI Alignment (`1d2ea18b`):** Rebuilt `libggml-base`, `libggml-cpu`, `libllama`, and `libllama-server-impl` on N5 with Intel `icx`/`icpx` 2026.1 (`libiomp5`/`libsvml`/`libimf`) instead of GCC 12/`libgomp` (which had caused dual-OpenMP contention and `-15.5%..-63.6%` CPU MoE slowdowns in `36a`).  
> 3. **All Step A Hard Gates Passed (`36b` + `36c2`, ZERO new env flags):**  
>    - **All 11 `models.ini` presets pass:** zero NaN; `nomic-embed-text-v1` `cos_sim=1.00000000` (`max_abs=0.000e+00`); 4/4 dense GPU presets `48/48 exact` + vision + `--jinja` tool calls + warm decider `0.234–0.247 s`; `Qwen3.6-35B` CPU **`24/24 exact, max_lp_diff=0.0000`** (`pp +5.6%, tg +0.4%`); `Qwen3.6-35B-Vulkan` `pp -0.6%, tg +0.1%` (near-tie flip @ tok 8); `gemma-4-26B` CPU **`24/24 exact, max_lp_diff=0.0000`** (`tg -2.4%`, 23-tok `pp -11.2%`); `gemma-4-26B-Vulkan` **`24/24 exact, max_lp_diff=0.0000`** (`tg -0.9%`).  
>    - **Calibrated `>= 49,152`-token `f16` KV parity (`Qwen3.5-4B-UD-Q8_K_XL`, `50,389` prompt tok, `seed=42, temp=0`):** **`64/64 exact`** (`sha=1447f8a130aab5d6`), `max_lp_diff=0.0517`, `pp 1541.49 -> 1659.19 (+7.6%)`, `tg 45.69 -> 45.63 (-0.1%)`.  
>    - **End-to-end Rehearsal (`engine2-rehearsal-llama-1`):** `apply` **`rc=0` in `21 s`** (`diff_inspect.py`: `none`), `rollback` **`rc=2` in `11 s`** (incl. `Qwen3.5-4B` cold load + oracle `'19'`).  
>    - **N5 Unit Tests:** `test-hot-experts`, `test-moe-cpu-mr` (`43,008,000` B bitwise equal), `test-moe-cpu-glu-fused` (`436,531,200` B bitwise equal), `test-kvhost-split` (`FAST_V2=0` and `FAST_V2=1`, max err `< 1e-5` / `0`) all PASS.

---

## 0. Binding Owner Rules

1. **NEVER quantise KV cache on new/tested configs — ALWAYS `f16` KV** (`cache-type-k = f16`, `cache-type-v = f16`, `cache-type-k-draft = f16`, `cache-type-v-draft = f16`). *(Note: existing untouched production `models.ini` still contains legacy `q8_0`/`bf16` entries on older presets; Step A does not edit `models.ini`.)*
2. **No YaRN / RoPE context scaling** — native context only (`262144` max).
3. **GPU0 VRAM cap:** Peak GPU0 VRAM must stay **`<= 15,500 MiB`**.
4. **Concurrency cap:** Cap Flash-Next at `parallel = 2` (`np=4` OOMs SYCL1 draft buffer).
5. **No untested global flag dumps:** Every change ships in isolated, independently gated steps (Step A -> Step B -> Step C -> Step D).
6. **Maintenance window & blackout rules:** `>= 1 h` advance notice from the overseer + explicit **GO** after re-review. **NEVER** cut over during **`07:20–09:30Z`** (backup + morning blackout, covering `09:00–09:30Z`), **`04:05–04:25 America/New_York`**, or any Noevia release/flip window.

---

## 1. Real Production Topology (Read-Only Audit, 2026-11-26)

| Container | Image | Status | Mem Limit (Live Usage) | GPU Device | Role |
|---|---|---|---|---|---|
| `noevia-inference-llama-1` | `autoengine-llama:5f60181-master` (`c851866569a3`) | `Exited (0)` (offline between windows) | `32 GiB` | GPU0 (`pci-0000:04:00.0-render` -> `renderD128`) | Main chat/router (`10.69.0.133:18000`) |
| `noevia-inference-llama-sycl-1` | `autoengine-llama:5f60181-master` | `Exited (0)` (stopped 9d ago) | `12 GiB` | GPU1 (`renderD129` -> `renderD128`) | P2 SYCL (`compose.sycl.yaml`); **stays stopped** |
| `noevia-inference-embed-1` | `noevia-embed:b11610-n5` | `Up (healthy)` | `3 GiB` (`333 MiB`) | None (CPU) | **Live embeddings** (`embeddinggemma-2-Q8_0` + `.vision`, port `18080`) |
| `noevia-inference-rerank-1` | `text-embeddings-inference:cpu-1.9` | `Up (healthy)` | `4 GiB` (`1.86 GiB`) | None (CPU) | **Live reranker** (`gte-multilingual-reranker-base`, port `18091`) |
| `noevia-inference-laya-1` | `cowork-laya:0.3.5-noevia5` | `Up (healthy)` | `6 GiB` (`1.96 GiB`) | None (CPU) | Decision/classifier service (`18040`, `LAYA_DECISION_TIMEOUT_S=1.8`) |
| `noevia-inference-kev-1` | `noevia-kev:0.13.0-n5` | `Up (healthy)` | `5 GiB` (`4.69 GiB`) | None (CPU) | `kev-0.8b` CPU decision helper (`11435`) |
| `noevia-inference-docling-1` | `cowork-docling:eb5a4523` | `Up (healthy)` | `6 GiB` (`811 MiB`) | None (CPU) | Document parser (`18031`) |
| `noevia-inference-ocr-1` | `cowork-ocr:eb5a4523` | `Up (healthy)` | `1 GiB` (`17 MiB`) | None (CPU) | OCR (`18032`) |
| `noevia-inference-model-loader-1` | `cowork-model-loader:75089810...` | `Up (healthy)` | `0.5 GiB` (`21 MiB`) | None (CPU) | Owns `/config` **RW**, `GPU_VRAM=noevia-inference-llama-1:6`, `HOST_RAM_RESERVE_GB=24` |
| `tailscale-router` | `tailscale/tailscale:stable` | `Up` | `0.25 GiB` (`47 MiB`) | `/dev/net/tun` | Network |

**Confirmation on embeddings & reranker:** Production embeddings (`embeddinggemma-2-Q8_0`) run on `noevia-inference-embed-1` and production reranking runs on `noevia-inference-rerank-1` (TEI CPU). Inside `llama-1`'s `models.ini`, `nomic-embed-text-v1` is still an active embedding preset (checked by `canary.sh`), while `embeddinggemma-2-Q8_0` and `qwen3-reranker-0.6b-q8_0` remain as legacy presets in `models.ini` (on both `master` and `speed-r5-au`, `embeddinggemma-2-Q8_0` returns HTTP 500 on `/v1/chat/completions` because it is an embedding model without `embedding=true`).

---

## 2. Staged Rollout Plan (4 Independently Gated Steps)

### Step A — Image Swap ONLY (Current Compose + Current `models.ini`, Zero New Flags)
- **Scope:** Change ONLY `image:` in `/srv/noevia-inference/compose.models.yaml` from `autoengine-llama:5f60181-master` (`c851866569a3`) to `autoengine-llama:5f60181-speed-r5-au` (`sha256:73ebd793bbc17d0ee76e3a840366ef78a0de4671ed7445bab009255fad300dd9`).
- **Unchanged in Step A:** `models.ini` (byte-identical, `sha256:2768e68c...`), GPU devices (GPU0 only), `mem_limit: 32g` / `memswap_limit: 32g`, container `environment:` (ZERO new env flags), command flags (`--fit on --fit-target 1024`).
- **Step A Prerequisites Status:**
  1. **[PASS]** Fix `GGML_CPU_MMID_GLU_FUSED` (`ecc46521`) and audit ALL custom `speed-ideas-5` CPU/Meta/SYCL/MoE flags -> 13 default-ON/changed flags fixed to default `0`/baseline (`ddca0d27`), rebuilt cleanly on N5 with Intel `icx`/`icpx` 2026.1 (`1d2ea18b`, all unit tests PASS).
  2. **[PASS]** Re-run all-11-preset router-mode suite (`36b` + warm MoE A/B `36c2`, `master` vs RC2 `speed-r5-au`, zero new flags): zero NaN, all 11 presets pass parity + vision + tool-call + decider checks; decode speed within `-2.4%..+0.8%` across all presets.
  3. **[PASS]** Calibrated `>= 49,152`-token `f16` KV same-seed (`seed=42, temp=0`) parity check on `Qwen3.5-4B-UD-Q8_K_XL` (`ctx-size=65536`, `50,389` prompt tokens): **`64/64 exact`**, `max_lp_diff=0.0517`, `pp +7.6%`, `tg -0.1%`.
  4. **[PASS]** Re-rehearse `engine2.sh rehearsal.conf apply` (`rc=0`, `21 s`) + `rollback` (`rc=2`, `11 s`) on `engine2-rehearsal-llama-1` with RC2 digest `73ebd793bbc1`.
  5. **[PENDING OVERSEER]** Overseer Opus + Neon delta re-review -> `>= 1 h` notice + window preflight + explicit **GO** + 30-min watch.

### Step B — Per-Model Scoped Optimization Flags (Separate Later Step)
- **Why separated:** `llama-server` router mode (`server-models.cpp:1235`) copies `base_env` into every child server process; `models.ini` currently supports per-section CLI args only, NOT per-section env vars.
- **Note on newly default-OFF flags for Step B/D configs:** Because `GGML_SYCL_FA_DPAS_F16`, `GGML_SYCL_FA_SHRINK_SCRATCH`, `GGML_SYCL_ASYNC_EVENT_WAIT`, `GGML_SYCL_ASYNC_H2D`, `GGML_SYCL_MOE_IQ_SLM`, `GGML_SYCL_MOE_MMV_Y`, `GGML_META_SHARD_FA_ALLOC`, `GGML_CPU_FA_F16_GROUPED_DECODE`, `GGML_CPU_FA_F16_FAST_DECODE`, `GGML_CPU_MMID_FLAT`, and `GGML_CPU_MMID_GLU_FUSED` now default to `0`/OFF in RC2, any future Step B/D model config that wants them must opt in explicitly (and keep `GGML_CPU_MMID_GLU_FUSED=0` until its 256-expert bug is fixed).
- **Unguarded global env vars that CANNOT go into shared `compose.models.yaml` without scoping/guards:**
  - `LLAMA_MOE_CACHE_DEV_MIB` (`llama-moe-cache.cpp:663`) & `LLAMA_MOE_CACHE_SEED` (`llama-moe-cache.cpp:790`): no per-model guard; fires on any preset using MoE cache (including `gemma-4-26B_q4_0-it-Vulkan` which sets `moe-cache-mib = 1536`).
  - `LLAMA_KV_SPLIT_HOT_CELLS` (`llama-kv-cache.cpp:240`): no per-model guard; fires on any offloaded non-MLA non-SWA full-attention layer with `v < kv_size`.
  - `LLAMA_MTP_DRAFT_VOCAB` (`llama-model.cpp:2222`): fires on any `LLM_ARCH_QWEN35` / `QWEN35MOE` / `QWEN4EXP` model with `n_layer_nextn > 0` — which includes existing production `Qwen3.5-4B-UD-Q8_K_XL` and `Qwen3.5-9B-UD-Q4_K_XL`.
- **Hard Gates for Step B:**
  1. Drop the ~60 global env dump. Either (a) patch `server-models.cpp` / `preset.cpp` to support per-section `env-*` keys (or convert model-specific flags to per-section CLI args in `models.ini`), OR (b) verify EVERY active production preset in `models.ini` under the exact minimal shared container env for parity + logprob margin + speed before enabling.
  2. Audit `noevia-inference-model-loader-1` (`compose.extra.json`: `MODELS_INI_PATH=/config/models.ini`, `/config` mounted RW, `GPU_VRAM=noevia-inference-llama-1:6`) to confirm it will not overwrite or reject custom `models.ini` keys.

### Step C — GPU1 Sharing + Container Memory Limit `32g -> 40g` (Separate Later Step)
- **Scope:** Expose second B50 render node (`/dev/dri/by-path/pci-0000:08:00.0-render` -> `/dev/dri/renderD129`) to `noevia-inference-llama-1` and raise `mem_limit` / `memswap_limit` from `32g` to `40g`.
- **GPU1 & Host Memory Budget:**
  - **GPU1:** Currently mapped only to `noevia-inference-llama-sycl-1` (P2 SYCL, `/srv/noevia-inference/compose.sycl.yaml`), which is `Exited (0)` and **must remain stopped** while `llama-1` uses GPU1.
  - **Host RAM (`61 GiB` physical; `12 GiB` used, `48 GiB` avail, `5.5 GiB` swap already in use):**
    - Sibling container limits total **`25.75 GiB`** (`embed 3g + laya 6g + rerank 4g + kev 5g + docling 6g + ocr 1g + model-loader 0.5g + tailscale 0.25g`; actual live RSS `~9.85 GiB`; plus transient `rclone` `3g`).
    - Step A (`32g` + `25.75g` = `57.75 GiB <= 61 GiB`): no overcommit.
    - Step C (`40g` + `25.75g` = `65.75 GiB > 61 GiB`): **`4.75 GiB` limit overcommit** on a host already using `5.5 GiB` swap. Requires explicit owner/overseer sign-off, `noevia-inference.slice` cgroup memory accounting check, and verification that `model-loader`'s `HOST_RAM_RESERVE_GB=24` does not conflict.
- **Hard Gates for Step C:** Rehearse 2-GPU container recreation + rollback; verify `noevia-inference-llama-sycl-1` stays stopped; confirm `MemAvailable >= 8 GiB` under load.

### Step D — New Models (`Qwen3.8-Flash-Next-IQ3_XXS` & `Qwen3.8-27B-UD-Q4_K_XL`, One Model at a Time)
- **Hard Gates before Step D (ALL required):**
  1. **GGUF & Seed Staging (real files or hardlinks inside `/srv/noevia-models/models/`):**
     - Hardlink (`ln`, same `/dev/nvme1n1p1` device `66305`, `121 GiB` free, zero extra disk) from `/srv/noevia-models/candidates/hf-downloads/` into `/srv/noevia-models/models/` and copy `/srv/noevia-models/b50-scratch/speed5/flashnext-0300-hot.tsv` (`sha256:9863f27ac1eeac3e1ee84cf428962f53302188be64eae052d6724f11eaa37b1f`) into `/srv/noevia-models/config/llamacpp/flashnext-0300-hot.tsv`; record `sha256sum` for every staged GGUF.
     - Confirm `noevia-inference-model-loader-1` does not reject or overwrite the new preset sections.
  2. **Re-run Parity & Quality Gates at Actual Production Config vs `:5f60181-master`:**
     - Re-run `34a` (Flash-Next 49K) at `LLAMA_MOE_CACHE_DEV_MIB=6800,3800` / `--moe-cache-mib 10600` with explicit opt-in flags on RC2 against `:5f60181-master` with logit-margin/top-k or perplexity verification.
     - Re-run `34b` (27B 49K) against `:5f60181-master` with fixed prompt counts (`rc=0`) and logit-margin/top-k or perplexity verification.
     - Measure quality with the needle-recall set (`34c` 128K `9/10`, `34e` 233K `9/10`) plus a small quality/PPL set.
  3. **27B `np=2` VRAM Gate:** `27B np=2` must pass at `<= 15,500 MiB` GPU0 (or ship 27B at `parallel = 1`).
  4. **`--fit on` vs `--tensor-split`:** Verify exact VRAM fit margins manually for every `tensor-split` preset.
  5. **Classifier / Decider 1.5 s Gate Resolution:** Either implement a real preemption fix meeting `<= 1.5 s` under 49K prefill, or obtain explicit overseer sign-off on a verified routing mitigation keeping classifier/decider calls on dedicated `laya`/`kev` containers.

---

## 3. Honest Parity, Speed, Rehearsal & Flag-Audit Evidence (RC2 `speed-r5-au`)

### 3.1 Step A Router-Mode All-11-Preset Verification (`36b` + warm MoE A/B `36c2`, `master` vs `speed-r5-au`, ZERO new flags)
Measured on `engine2-rehearsal-llama-1` (GPU0, `32g`, exact copy of live `models.ini`, `--models-max 1`, `seed=42, temp=0`, `logprobs=true, top_logprobs=5`). In `36b`, the `Qwen3.6-35B` CPU probe overlapped a transient page-cache reclaim PSI event (`MEMWATCH` PSI 13 at `02:12:14Z`); `36c2` ran a clean 1-warmup + 2-repeat A/B on the 3 MoE presets with zero cold-mmap jitter:

| Preset in `models.ini` | Type | Token Match (`au` vs `master`) | Max Logprob Diff | `master` `pp / tg` | `speed-r5-au` `pp / tg` | Vision / Tool / Decider | Verdict |
|---|---|---|---|---|---|---|---|
| `Qwen3.5-4B-UD-Q8_K_XL` | GPU chat + mmproj | **48/48 exact** | `0.0256` | `217.0 / 57.1` | `207.5 / 57.2 (+0.3% tg)` | Vision exact, tool `n=1`, decider `0.248s -> 0.244s` | **PASS** |
| `Qwen3.5-9B-UD-Q4_K_XL` | GPU chat + mmproj | **48/48 exact** | `0.0489` | `209.2 / 68.2` | `210.4 / 67.5 (-1.0% tg)` | Vision exact, tool `n=1`, decider `0.238s -> 0.234s` | **PASS** |
| `gemma-4-E4B-it-qat-UD-Q4_K_XL` | GPU chat + mmproj | **48/48 exact** | **`0.0000`** | `250.5 / 52.9` | `247.8 / 53.0 (+0.2% tg)` | Vision exact, tool `n=1`, decider `0.248s -> 0.247s` | **PASS** |
| `gemma-4-12b-it-qat-q4_0` | GPU chat + mmproj | **48/48 exact** | **`0.0000`** | `65.9 / 23.8` | `66.1 / 24.0 (+0.8% tg)` | Vision exact, tool `n=1` | **PASS** |
| `nomic-embed-text-v1` | Embedding (768-d) | **`cos_sim=1.00000000`** | **`max_abs=0.000e+00`** | `0.41s wall` | `0.56s wall` | N/A | **PASS** |
| `qwen3-reranker-0.6b-q8_0` | Legacy (live on `rerank-1`) | **Exact text match** | N/A | `1.08s wall` | `1.17s wall` | N/A | **PASS** |
| `embeddinggemma-2-Q8_0` | Legacy (live on `embed-1`) | HTTP 500 on both | N/A | N/A | N/A | Live on `embed-1` | **N/A (matches master)** |
| `Qwen3.6-35B-A3B-UD-Q4_K_XL` | CPU-only MoE | **24/24 exact** *(was 0/24 NaN)* | **`0.0000`** | `77.9 / 16.05` *(36c2)* | **`82.3 (+5.6%) / 16.11 (+0.4%)`** *(36c2)* | N/A | **PASS** |
| `Qwen3.6-35B-A3B-UD-Q4_K_XL-Vulkan` | GPU+CPU MoE | `8/24` (near-tie @tok 8: `-1.06/-1.10` vs `-1.01/-1.16`) | `0.1459` | `124.5 / 34.77` *(36c2)* | **`123.7 (-0.6%) / 34.80 (+0.1%)`** *(36c2)* | N/A | **PASS** |
| `gemma-4-26B_q4_0-it` | CPU-only MoE | **24/24 exact** | **`0.0000`** | `108.2 / 23.28` *(36c2)* | `96.1 (-11.2% on 23 tok) / 22.72 (-2.4%)` *(36c2)* | N/A | **PASS** |
| `gemma-4-26B_q4_0-it-Vulkan` | GPU+CPU MoE | **24/24 exact** | **`0.0000`** | `47.0 / 24.9` | `47.1 (+0.0%) / 24.7 (-0.9%)` | N/A | **PASS** |

#### Calibrated `>= 49,152`-Token `f16` KV Step A Parity Check (`36b`, ZERO new flags)
Model: `Qwen3.5-4B-UD-Q8_K_XL` (`ctx-size=65536`, `cache-type-k/v=f16`, `--spec-type draft-mtp`, `seed=42`, `temp=0`, `1,373` synthetic records = **`50,389` prompt tokens**, `64` completion tokens):
- **`autoengine-llama:5f60181-master`**: `pp=1541.49 tok/s`, `tg=45.69 tok/s`, `sha256=1447f8a130aab5d6`
- **`autoengine-llama:5f60181-speed-r5-au` (RC2)**: `pp=1659.19 tok/s (+7.6%)`, `tg=45.63 tok/s (-0.1%)`, `sha256=1447f8a130aab5d6`
- **Parity verdict:** **`64/64` exact token match (`191/191` chars)**, **`max_lp_diff = 0.0517`** -> **PASS**.

### 3.2 Parity Tolerance (Honest Statement — No "Exact F32 Parity" Claim)
- Even with every custom optimization defaulted OFF in Step A, SYCL floating-point reduction order on Intel Arc B50 does **not** guarantee bitwise logit identity on every GPU/hybrid model:
  - In `36b`, `gemma-4-E4B`, `gemma-4-12b`, `gemma-4-26B` (CPU & Vulkan), `Qwen3.6-35B` CPU, and `nomic-embed-text-v1` all matched `master` to `0.0000` max logprob/vector diff, while `Qwen3.5-4B` (`0.0256` short / `0.0517` at 50K), `Qwen3.5-9B` (`0.0489`), and `Qwen3.6-35B-Vulkan` (`0.1459`, near-tie flip at tok 8 with `0.038` logprob margin) show expected non-zero SYCL float drift.
  - On `gemma-4-26B_q4_0-it` (CPU-only MoE), `tg` is `-2.4%` (`23.28 -> 22.72`) and 23-token `pp` is `-11.2%` (`108.2 -> 96.1`, ~25 ms absolute delta; likely N5 `-DGGML_NATIVE=OFF -DGGML_AVX_VNNI=ON` vs MS02 `-DGGML_NATIVE=ON` instruction scheduling; well within the 15% rollback trigger).
  - For future Step D long-context opt-in flags (`FA_DPAS_F16`, etc.), `34a` (Flash-Next 49K) diverged at tokens `21/1/12` and `34b` (27B 49K) matched `36/64` vs older `speed-r5-ae`; quality on long-context opt-in configs is gated by needle-recall (`34c` 128K `9/10`, `34e` 233K `9/10`) **plus** logit-margin / top-k logprob / perplexity checks.

### 3.3 Rehearsed Swap & Rollback Timing (`36b`, `engine2-rehearsal-llama-1`, GPU0)
Rehearsed end-to-end with `/home/sebastian/noevia-work/handoff-local/flips/engine2-speed-r5-au/engine2.sh` (`apply` and `rollback` only — no `up` verb) on `engine2-rehearsal-llama-1` using an exact copy of live `models.ini`, `OLD = sha256:c851866569a380f29e715d398bc413fff59dc7c0c38622b0a4c3ccbd449c18a2`, `NEW = sha256:73ebd793bbc17d0ee76e3a840366ef78a0de4671ed7445bab009255fad300dd9`:

| Phase | Command | Exit Code | Measured Time (Rehearsal, 5 s healthcheck) | Breakdown | Production Estimate (30 s healthcheck) |
|---|---|---|---|---|---|
| **Apply** | `bash engine2.sh rehearsal.conf apply` | **`0`** (`APPLY PASS`) | **21 s** | `+1 s` compose up, `+11 s` healthy, `diff_inspect.py` (`none (only image-derived)`), `+9 s` `Qwen3.5-4B-UD-Q8_K_XL` load + oracle `'19'` | **~40–50 s** (+ `app.cjs` canary `~60–120 s`) |
| **Rollback** | `bash engine2.sh rehearsal.conf rollback` | **`2`** (`ROLLBACK OK`) | **11 s** | `+0 s` sha256-verified compose + `models.ini` restore, `+0 s` compose up, `+5 s` healthy, `+5 s` `Qwen3.5-4B-UD-Q8_K_XL` cold load + oracle `'19'` | **~35–45 s** (4B/E4B load); **~60–90 s** (larger model load) |

### 3.4 Complete Default-OFF Flag Audit (`5f60181-master` -> `speed-ideas-5 @ 1d2ea18b`)
Every custom env flag added in `engine/llama/{ggml,src,tools,common}` since `5f60181-master` was audited. **13 flags** defaulted ON (or differed from `5f60181-master`) and were fixed in commit `ddca0d27` (marked **FIXED** below); all remaining flags were verified default `0`/OFF (or strictly gated behind a default-OFF parent flag):

#### A. Fixed in `ddca0d27` (Default-ON -> Default-OFF / `5f60181` Baseline)
| Flag | File:Line (`engine/llama/...`) | Previous Default | RC2 Default | Notes |
|---|---|---|---|---|
| `GGML_CPU_MMID_GLU_FUSED` | `ggml/src/ggml-cpu/ggml-cpu.c:3549` | `1` (ON, `ecc46521`) | **`0` (OFF)** | **FIXED** — caused `Qwen3.6-35B` CPU NaN logits (`35d`) |
| `GGML_CPU_MMID_FLAT` | `ggml/src/ggml-cpu/ggml-cpu.c:1870` | `1` (ON, `99b6cf00`) | **`0` (OFF)** | **FIXED** — flat work-stealing CPU `MUL_MAT_ID` |
| `GGML_CPU_FA_F16_GROUPED_DECODE` | `ggml/src/ggml-cpu/ops.cpp:10736` | `1` (ON, `a163b459`) | **`0` (OFF)** | **FIXED** — opt-in CPU F16 grouped GQA decode |
| `GGML_CPU_FA_F16_FAST_DECODE` | `ggml/src/ggml-cpu/ops.cpp:10745` | `1` (ON, `37c4052d`) | **`0` (OFF)** | **FIXED** — opt-in AVX2+F16C CPU F16 FA decode |
| `GGML_META_SHARD_FA_ALLOC` | `ggml/src/ggml-backend-meta.cpp:329` | `1` (ON, `4e9a0eb5`) | **`0` (OFF)** | **FIXED** — opt-in Meta FA alloc sharding |
| `GGML_SYCL_FA_DPAS_F16` | `ggml/src/ggml-sycl/fattn-dpas.cpp:52` | `1` (ON, `c0b0a831`) | **`0` (OFF)** | **FIXED** — opt-in Xe2 DPAS F16 KV FA |
| `GGML_SYCL_FA_SHRINK_SCRATCH` | `ggml/src/ggml-sycl/fattn.cpp:459` | `1` (ON, `13550481`) | **`0` (OFF)** | **FIXED** — opt-in FA scratch shrink |
| `GGML_SYCL_ASYNC_EVENT_WAIT` | `ggml/src/ggml-sycl/ggml-sycl.cpp:142,515` | `1` (ON, `aee4089d`) | **`0` (OFF)** | **FIXED** — opt-in SYCL async event wait |
| `GGML_SYCL_ASYNC_H2D` | `ggml/src/ggml-sycl/ggml-sycl.cpp:143,516` | `1` (ON, `aee4089d`) | **`0` (OFF)** | **FIXED** — opt-in SYCL pinned-ring async H2D |
| `GGML_SYCL_MOE_IQ_SLM` | `ggml/src/ggml-sycl/mmvq.cpp:3721` | `1` (ON, `aee4089d`) | **`0` (OFF)** | **FIXED** — opt-in IQ2/IQ3 SLM MoE MMVQ |
| `GGML_SYCL_MOE_IQ3_SLM` | `ggml/src/ggml-sycl/mmvq.cpp:3724,3906` | `1` (ON, `99b6cf00`) | **`0` (OFF)** | **FIXED** — routed through `ggml_sycl_moe_iq_slm_enabled()` |
| `GGML_SYCL_MOE_MMV_Y` | `ggml/src/ggml-sycl/mmvq.cpp:3428` | `4` (`c0b0a831`) | **`1` (`GGML_SYCL_MMV_Y`)** | **FIXED** — matches `5f60181-master` baseline `MMV_Y=1` |
| `LLAMA_MOE_CACHE_LOG_EVERY` | `src/llama-moe-cache.cpp:485,592` | `480` (`1de4d4fb`) | **`0` (OFF)** | **FIXED** — zero extra stats logging at default env |

#### B. Verified Already Default `0`/OFF (or Strictly Gated by a Default-OFF Parent)
| Flag | File:Line (`engine/llama/...`) | Default | Gate / Behavior at Zero Env |
|---|---|---|---|
| `GGML_META_TRACE` / `_SUBGRAPH` / `_INPUTS` | `ggml/src/ggml-backend-meta.cpp:2725,2729,2738`; `src/llama-context.cpp:2485` | `0` / `-1` / `0` | Diagnostic logging off |
| `GGML_SCHED_ASYNC_INPUT_H2D` | `ggml/src/ggml-backend.cpp:2457` | `0` | Sync H2D (matches `master`) |
| `GGML_CPU_MMID_MULTIROW` | `ggml/src/ggml-cpu/ggml-cpu.c:1504,1533` | `0` | Off; also gates `GGML_CPU_MMID_MAYA` (`:1505`) |
| `GGML_CPU_OP_PROF` | `ggml/src/ggml-cpu/ggml-cpu.c:3605` | `0` | Off |
| `GGML_CPU_FA_F16_FAST_V2` | `ggml/src/ggml-cpu/ops.cpp:10324` | `0` | Off (`35a` `9d0a06e9`; also gated by `F16_FAST_DECODE=0`) |
| `GGML_CPU_FA_F16_CHUNK_TOK` | `ggml/src/ggml-cpu/ops.cpp:10339` | `1024` | Only used inside `F16_FAST_DECODE` (default `0`) |
| `GGML_CPU_FA_Q8_GROUPED_DECODE` / `_FAST_DECODE` / `_TILED` | `ggml/src/ggml-cpu/ops.cpp:10725,10756,10844` | `0` | Off; gates `_FAST_NO_VNNI` (`:9448`), `_PREFETCH` (`:9456,:9867`), `_V_SKIP_EPS` (`:9460`), `_LOGIT_SKIP` (`:9464`), `_NEXT_LAYER_PREFETCH` (`:9468`), `_VNNI_PREFILL` (`:9876`) |
| `GGML_SYCL_OP_PROFILE_MAX_ROWS` | `ggml/src/ggml-sycl/b50link.cpp:282` | `0` | Gated by `GGML_SYCL_OP_PROFILE` (default `0`) |
| `GGML_SYCL_FA_DPAS_SHARED_KV` / `_VERIFY_PLAN` | `ggml/src/ggml-sycl/fattn-dpas.cpp:861,892` | `0` / `0` | Off; gates `_SHARED_KV_MIN_Q` (`:862`, default `1`) |
| `GGML_SYCL_SPARSE_FA_FAST` | `ggml/src/ggml-sycl/fattn-sparse.cpp:40` | `0` | Off |
| `GGML_SYCL_DNN_DETERMINISTIC` | `ggml/src/ggml-sycl/gemm.hpp:64,137` | `0` | Off |
| `GGML_SYCL_FA_ONEDNN_NOSYNC` | `ggml/src/ggml-sycl/ggml-sycl.cpp:492` | `0` | Off |
| `GGML_SYCL_XMX_FIXED_DECODE_TILE` | `ggml/src/ggml-sycl/ggml-sycl.cpp:502` | `0` | Off |
| `GGML_SYCL_BF16_NCOLS` | `ggml/src/ggml-sycl/ggml-sycl.cpp:511` | `0` | Off |
| `GGML_SYCL_INDEXER_TILED` / `_DPAS` | `ggml/src/ggml-sycl/ggml-sycl.cpp:512,513` | `0` / `0` | Off |
| `GGML_SYCL_GDN_COLS` | `ggml/src/ggml-sycl/ggml-sycl.cpp:514` | `0` | **`auto`** (active `C=4` GDN kernel, upstream `#32456`; `-1` is legacy — explains the `+7.6%` prefill gain and `0.0517` max logprob diff on the 3 SYCL GDN presets) |
| `GGML_SYCL_MMID_Q2_0` / `_STATS` / `_GLU_FUSED` / `_GROUPED` | `ggml/src/ggml-sycl/ggml-sycl.cpp:518,519,559,560` | `0` | Off |
| `GGML_SYCL_MMID_MMVQ_MAX_TOKENS` | `ggml/src/ggml-sycl/ggml-sycl.cpp:558` | `1` | Matches `5f60181-master` (`n_tokens == 1`) |
| `GGML_SYCL_INT8_PREFILL` / `REORDER_IQ4_GLU` / `Q8_1_CACHE` | `ggml/src/ggml-sycl/ggml-sycl.cpp:555,556,557` | `0` | Off |
| `GGML_SYCL_SPARSE_FA_MAX_ROWS` / `ZERO_PADDING_KERNEL` | `ggml/src/ggml-sycl/ggml-sycl.cpp:563,939` | `0` | Off |
| `GGML_SYCL_TRACE_FFN_LAYER` / `ALIGN_FFN_DECODE` / `ALIGN_PLAIN_GLU` | `ggml/src/ggml-sycl/ggml-sycl.cpp:5786,5844`; `mmvq.cpp:4825` | `-1` / `0` / `0` | Off |
| `GGML_SYCL_QUANT_REUSE` / `_V2` / `MOE_FAST_V2` / `MOE_IQ_SIMD16` | `ggml/src/ggml-sycl/mmvq.cpp:1641,1452,2939,3159,3494` | `0` | Off (`MOE_IQ_SLM_Y` `:3147,:3482` gated by `MOE_IQ_SLM=0`) |
| `LLAMA_KV_HOST_LAYERS` / `_FROM` / `_GPU1_HEAVY` / `SPLIT_HOT_CELLS` | `src/llama-kv-cache.cpp:177,180,183,240` | `0` | Off; gates `KV_HOST_CPU_MAX_TOKENS` (`llama-graph.cpp:3285`), `KV_HOST_GPU_PREFILL_MIN` (`:3304`), `KV_HOST_GPU_TILE` (`:3308`, `llama-context.cpp:3601`), `KV_HOST_SYCL_PINNED` (`:312,:357`), `HUGEPAGE` (`:427`), `PINNED` (`:435`) |
| `LLAMA_KV_HOST_GPU_PREFILL` | `ggml/src/ggml-backend.cpp:953,2046`; `src/llama-context.cpp:683` | `0` | Off; gates `KV_HOST_GPU_ASYNC_H2D` (`:954`) & `DIRECT_F16` (`llama-graph.cpp:3554`) |
| `LLAMA_QWEN35_MTP_KV_ONLY` / `ALIGN_PREFILL_FFN` / `TRACE_TARGET_LOGITS` | `src/llama-context.cpp:1042,1657`; `src/models/qwen35.cpp:179,525` | `0` | Off |
| `AE_HOT_EXPERTS` / `AE_STATIC_EXPERT_SPLIT` / `_GPU0_MIB` | `src/llama-hot-experts.cpp:524,583,712,728,732` | unset / `0` | Off |
| `AE_LOAD_TIMING` / `AE_LOAD_HYGIENE` / `LLAMA_OUTPUT_HEAD_FIRST` | `src/llama-model-loader.cpp:1539,1573,1700`; `src/llama-model.cpp:2059` | `0` | Off |
| `LLAMA_MOE_CACHE_NEG_SLOT` / `ADAPT_EVERY` / `PROMPT_WARM` / `DEV_MIB` / `PREFETCH` / `SEED` | `src/llama-moe-cache.cpp:580,583,595,663,786,790` | `0` / unset | Off; gates `ADAPT_SWAPS` (`:586`), `ADAPT_GAIN` (`:589`), `PROMPT_WARM_*` (`:598,:601,:607`), `PIN_FRAC` (`:793`), `SORT_SEED` (`:808`) |
| `LLAMA_COMMON_VERIFY_WIDTH` / `PREFILL_CHUNK_WHILE_DECODE` / `DECODE_TIMESLICE` / `SHORT_FIRST` | `tools/server/server-context.cpp:3952,4035,4039,4062` | `0` | Off |

---

## 4. Rollout & Rollback Kit (`/home/sebastian/noevia-work/handoff-local/flips/engine2-speed-r5-au/`)

Saved BEFORE files and `SHA256SUMS.before` (verified against live `/srv/noevia-inference/` and `/srv/noevia-models/config/llamacpp/` on 2026-11-26):
- `compose.models.yaml.before`: `4c248f2abb0d35152d454ff9001e6cf3c3a8fd8a5f49e2b1d4552666dfb6f43f`
- `models.ini.before`: `2768e68ce5f47f794f45ffd504b1aa045fbde41a330b75b493cf0a47dd2f158f`
- `models-before.txt`: `f4f77ca5cec2daf1ef19c738b5d181f1fc94db1c19b6162c4c03e919733cbea7`
- `OLD` image digest: `sha256:c851866569a380f29e715d398bc413fff59dc7c0c38622b0a4c3ccbd449c18a2` (`autoengine-llama:5f60181-master`)
- `NEW` image digest (RC2): `sha256:73ebd793bbc17d0ee76e3a840366ef78a0de4671ed7445bab009255fad300dd9` (`autoengine-llama:5f60181-speed-r5-au`)
- Step A compose diff (`compose.models.yaml.before` -> `compose.models.yaml.stepA`): changes **ONLY** `image:` line.

**Supported verbs (matches `engine1.sh`):**
- Apply: `bash /home/sebastian/noevia-work/handoff-local/flips/engine2-speed-r5-au/engine2.sh /home/sebastian/noevia-work/handoff-local/flips/engine2-speed-r5-au/prod-stepA.conf apply`
- Rollback: `bash /home/sebastian/noevia-work/handoff-local/flips/engine2-speed-r5-au/engine2.sh /home/sebastian/noevia-work/handoff-local/flips/engine2-speed-r5-au/prod-stepA.conf rollback`

`engine2.sh` enforces: global `flock` on fd 9 (`LOCKF=$D/engine2.lock`), `setsid` phase isolation + monotonic deadline, preflight verification that BOTH `compose.models.yaml.before` and `compose.models.yaml.stepA` `image:` tags resolve to exact digests `$OLD` (`sha256:c851866569a3...`) and `$NEW` (`sha256:73ebd793bbc1...`) (and `phase-rollback.sh` re-verifies `$OLD` tag -> `$OLD` digest before restoring), preflight check that `OLD` is `healthy 0` and live `compose.models.yaml` + `models.ini` + `models-before.txt` match `SHA256SUMS.before`, automatic rollback on any apply/canary failure, and sha256-verified restoration of BOTH `compose.models.yaml` and `models.ini` on rollback. *(Rehearsal note: isolated `rehearsal/` compose omits `cgroup_parent`, the `models` network, and `CANARY_MODE=prod` Noevia `app.cjs`/TEI/Diary checks; all of those run live under `prod-stepA.conf`.)*

---

## 5. Maintenance Window Order, Verification & Auto-Rollback Triggers

### 5.1 Window Order (Pending Overseer Opus + Neon Delta Re-Review & GO)
1. **Notice & Blackout Check:** Overseer posts **`>= 1 h` advance notice** and explicit **GO** after re-review. Confirm window does NOT overlap **`07:20–09:30Z`**, **`04:05–04:25 America/New_York`**, or any Noevia release/flip window.
2. **Pause Eval Queue:** Set `~/noevia-work/evals/queue/PAUSE` and confirm `evalq status` shows zero running jobs and zero lock holders.
3. **Verify Saved Checksums:** Confirm `sha256sum -c SHA256SUMS.before` and verify live `/srv/noevia-inference/compose.models.yaml` and `/srv/noevia-models/config/llamacpp/models.ini` match.
4. **Start `OLD` Container (Precondition):** Because `noevia-inference-llama-1` is intentionally offline between windows, `b50-manager` starts `noevia-inference-llama-1` on `OLD` (`5f60181-master`) and confirms `healthy 0`. (`engine2.sh apply` refuses if `OLD` is not `healthy 0`.)
5. **Manager Applies:** Manager runs `bash engine2.sh prod-stepA.conf apply` (recreates container, runs `diff_inspect.py`, runs `canary.sh` including model list check, `Qwen3.5-4B` oracle, `nomic-embed-text-v1` 768-d check, Noevia `app/app.cjs` [thinking, vision, project tool read, TEI rerank], `cowork-web-1` healthy, and `cowork-diary-1` -> `llama:8080/health` relay).
6. **Overseer Verification & 30-Min Watch:**
   - Web health (`cowork-web-1` healthy, `https://noevia.daserver.work` OK).
   - One native chat turn returning HTTP 200.
   - Classifier/decider timeouts `0` and `laya-1` decider latency `<= 1.8 s` (its real timeout).
   - One Diary answer grounded & coherent.
   - One tool turn returning valid `tool_calls`.
   - Watch **30 min** (`/health`, `/metrics`, GPU0 VRAM, `docker logs --tail 50 noevia-inference-llama-1`).
   - **Post-swap state (`llama-1` STAYS UP):** After Step A passes and the 30-min watch completes, **`noevia-inference-llama-1` STAYS UP** so production chat remains available. No auto-stop watcher (`pb*-win.sh`) is armed for this window (verified zero running). Neither side posts the legacy end-of-series phrase; instead `b50-manager` closes the window by posting `llama1-stepA: COMPLETE` to `~/noevia-work/agents/inbox.md`. `~/noevia-work/evals/queue/PAUSE` remains in place while `llama-1` holds GPU0 so 2-GPU engine jobs do not contend with live production chat until the owner decides on daytime-chat vs engine-queue scheduling.

### 5.2 Auto-Rollback Triggers (Immediate `engine2.sh prod-stepA.conf rollback`)
Trigger immediate rollback if **ANY** of the following occurs:
1. Container does not become `healthy` within the time budget (`240 s` health wait / `600 s` apply budget) or restarts (`RestartCount > 0`).
2. Model load failure or any unexpected non-200 HTTP response *(expected `"no model"` HTTP 400s while router mode is actively reloading a model are NOT a fault)*.
3. Any classifier/decider timeout, or `laya-1` decider latency `> 1.8 s`.
4. Decode or prefill speed drops `> 15%` below `master` baseline on a quiet host.
5. Any GPU, memory, SYCL, Level Zero, or `GGML_ASSERT` error in container logs.
6. Peak GPU0 VRAM exceeds **`15,500 MiB`**.
7. Any empty, NaN, garbled, or malformed tool-call output.
