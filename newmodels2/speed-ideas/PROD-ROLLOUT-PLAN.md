# Production Rollout Plan v2 — `noevia-inference-llama-1` (`speed-ideas-5`)

**Status:** **STAGED PLAN v2 — STEP A HELD PENDING `GGML_CPU_MMID_GLU_FUSED` DEFAULT-OFF FIX**  
**Author:** B50 Release Engineer (Neon #7)  
**Date:** 2026-11-26  
**Target host:** MS02 (2x Intel Arc Pro B50 16 GiB, 61 GiB physical RAM / 64 GiB nominal)  
**Target container:** `noevia-inference-llama-1` (`/srv/noevia-inference/compose.models.yaml`, `10.69.0.133:18000` -> `8080`, router mode `--models-preset /config/models.ini --models-max 1 --metrics`; intentionally `Exited (0)` between manager windows)  
**Current production (`OLD`):** `autoengine-llama:5f60181-master` (`sha256:c851866569a380f29e715d398bc413fff59dc7c0c38622b0a4c3ccbd449c18a2`, `16.9 GB`)  
**Evaluated RC (`NEW`):** `autoengine-llama:5f60181-speed-r5-as` (`sha256:394917c96707370bda64a33aa2a2d9a4ce3cc04ecf07afac396a868cbb5ed73d`, `17.3 GB`, built from `speed-ideas-5 @ 40006d9f`)  
**Rollback & apply kit:** `/home/sebastian/noevia-work/handoff-local/flips/engine2-speed-r5-as/`

> **CRITICAL FINDING FROM STEP A ALL-PRESET ROUTER REHEARSAL (`35d`, 2026-11-26):**  
> Testing all 11 current `models.ini` presets in router mode with **zero new env flags** on `autoengine-llama:5f60181-speed-r5-as` passed 4/4 dense GPU chat presets (`48/48` exact match, vision, `--jinja` tool calls, decider `0.236–0.244 s`) and `nomic-embed-text-v1` (`cos_sim=0.99973854`), **but caught a production BLOCKER on 3 MoE presets**:
> 1. `Qwen3.6-35B-A3B-UD-Q4_K_XL` (CPU-only MoE): **NaN logits (`['$', None]`, `0/24` tok match)**.
> 2. `Qwen3.6-35B-A3B-UD-Q4_K_XL-Vulkan` (GPU+CPU MoE): **`tg` regressed `-40.5%` (`34.36 -> 20.46`)**, `pp -33.2%`.
> 3. `gemma-4-26B_q4_0-it` (CPU-only MoE): **`tg` regressed `-24.2%` (`22.87 -> 17.33`)**, `pp -65.3%`.
>
> **Root cause:** Commit `ecc46521` set `GGML_CPU_MMID_GLU_FUSED` **default ON** in `libggml-cpu.so` (violating the zero-active-default invariant). **Step A MUST NOT ship on `394917c96707`** until either (a) the RC image is rebuilt with `GGML_CPU_MMID_GLU_FUSED` default `0` (and all other `speed-ideas-5` CPU/SYCL flags verified default `0`) and `35d` is re-run green across all 11 presets + 49K parity, or (b) the overseer explicitly retires and removes those 3 MoE presets from `models.ini`.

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

**Confirmation on embeddings & reranker:** Production embeddings (`embeddinggemma-2-Q8_0`) run on `noevia-inference-embed-1` and production reranking runs on `noevia-inference-rerank-1` (TEI CPU). Inside `llama-1`'s `models.ini`, `nomic-embed-text-v1` is still an active embedding preset (checked by `canary.sh`), while `embeddinggemma-2-Q8_0` and `qwen3-reranker-0.6b-q8_0` remain as legacy presets in `models.ini` (on both `master` and `speed-r5-as`, `embeddinggemma-2-Q8_0` returns HTTP 500 on `/v1/chat/completions` because it is an embedding model without `embedding=true`).

---

## 2. Staged Rollout Plan (4 Independently Gated Steps)

### Step A — Image Swap ONLY (Current Compose + Current `models.ini`, Zero New Flags)
- **Scope:** Change ONLY `image:` in `/srv/noevia-inference/compose.models.yaml` from `autoengine-llama:5f60181-master` (`c851866569a3`) to the verified RC digest.
- **Unchanged in Step A:** `models.ini` (byte-identical, `sha256:2768e68c...`), GPU devices (GPU0 only), `mem_limit: 32g` / `memswap_limit: 32g`, container `environment:` (ZERO new env flags), command flags (`--fit on --fit-target 1024`).
- **Step A Prerequisites (Hard Gates before GO):**
  1. Fix `GGML_CPU_MMID_GLU_FUSED` default-on bug (`ecc46521`) in a clean RC rebuild and verify every `speed-ideas-5` CPU/SYCL flag defaults to `0`.
  2. Re-run `35d` router-mode all-11-preset suite (`master` vs new RC, zero new flags): zero NaN, all 11 presets pass parity + logprob margin + vision + tool-call + decider checks, speed within `<= 5%` of `master`.
  3. Run `>= 49,152`-token `f16` KV same-seed (`seed=42, temp=0`) parity check on `Qwen3.5-4B-UD-Q8_K_XL` (`ctx-size=65536`, prompt `49,152–52,000` tok; `35d` hit HTTP 400 because 1950 synthetic lines exceeded `65536` tokens — calibrate line count to `~1500` lines / `~50K` tok) and record exact token match + max logprob diff.
  4. Re-rehearse `engine2.sh rehearsal.conf apply` + `rollback` on the rebuilt RC digest.
  5. Complete window preflight + overseer GO + 30-min watch.

### Step B — Per-Model Scoped Optimization Flags (Separate Later Step)
- **Why separated:** `llama-server` router mode (`server-models.cpp:1235`) copies `base_env` into every child server process; `models.ini` currently supports per-section CLI args only, NOT per-section env vars.
- **Unguarded global env vars that CANNOT go into shared `compose.models.yaml` without scoping/guards:**
  - `LLAMA_MOE_CACHE_DEV_MIB` (`llama-moe-cache.cpp:663`) & `LLAMA_MOE_CACHE_SEED` (`llama-moe-cache.cpp:790`): no per-model guard; fires on any preset using MoE cache (including `gemma-4-26B_q4_0-it-Vulkan` which sets `moe-cache-mib = 1536`).
  - `LLAMA_KV_SPLIT_HOT_CELLS` (`llama-kv-cache.cpp:240`): no per-model guard; fires on any offloaded non-MLA non-SWA full-attention layer with `v < kv_size`.
  - `LLAMA_MTP_DRAFT_VOCAB` (`llama-model.cpp:2222`): fires on any `LLM_ARCH_QWEN35` / `QWEN35MOE` / `QWEN4EXP` model with `n_layer_nextn > 0` — which includes existing production `Qwen3.5-4B-UD-Q8_K_XL` and `Qwen3.5-9B-UD-Q4_K_XL`.
- **Hard Gates for Step B:**
  1. Drop the ~60 global env dump. Either (a) patch `server-models.cpp` / `preset.cpp` to support per-section `env-*` keys (or convert model-specific flags to per-section CLI args in `models.ini`), OR (b) verify EVERY active production preset in `models.ini` (`Qwen3.5-4B`, `Qwen3.5-9B`, `gemma-4-E4B`, `gemma-4-12b`, `Qwen3.6-35B` CPU/Vulkan, `gemma-4-26B` CPU/Vulkan, `nomic-embed`) under the exact minimal shared container env for parity + logprob margin + speed before enabling.
  2. Audit `noevia-inference-model-loader-1` (`compose.extra.json`: `MODELS_INI_PATH=/config/models.ini`, `/config` mounted RW, `GPU_VRAM=noevia-inference-llama-1:6`) to confirm it will not overwrite or reject custom `models.ini` keys.

### Step C — GPU1 Sharing + Container Memory Limit `32g -> 40g` (Separate Later Step)
- **Scope:** Expose second B50 render node (`/dev/dri/by-path/pci-0000:08:00.0-render` -> `/dev/dri/renderD129`) to `noevia-inference-llama-1` and raise `mem_limit` / `memswap_limit` from `32g` to `40g`.
- **GPU1 & Host Memory Budget:**
  - **GPU1:** Currently mapped only to `noevia-inference-llama-sycl-1` (P2 SYCL, `/srv/noevia-inference/compose.sycl.yaml`), which is `Exited (0)` and **must remain stopped** while `llama-1` uses GPU1.
  - **Host RAM (`61 GiB` physical; `12 GiB` used, `48 GiB` avail, `5.4 GiB` swap already in use):**
    - Sibling container limits total **`25.75 GiB`** (`embed 3g + laya 6g + rerank 4g + kev 5g + docling 6g + ocr 1g + model-loader 0.5g + tailscale 0.25g`; actual live RSS `~9.85 GiB`; plus transient `rclone` `3g`).
    - Step A (`32g` + `25.75g` = `57.75 GiB <= 61 GiB`): no overcommit.
    - Step C (`40g` + `25.75g` = `65.75 GiB > 61 GiB`): **`4.75 GiB` limit overcommit** on a host already using `5.4 GiB` swap. Requires explicit owner/overseer sign-off, `noevia-inference.slice` cgroup memory accounting check, and verification that `model-loader`'s `HOST_RAM_RESERVE_GB=24` does not conflict.
- **Hard Gates for Step C:** Rehearse 2-GPU container recreation + rollback; verify `noevia-inference-llama-sycl-1` stays stopped; confirm `MemAvailable >= 8 GiB` under load.

### Step D — New Models (`Qwen3.8-Flash-Next-IQ3_XXS` & `Qwen3.8-27B-UD-Q4_K_XL`, One Model at a Time)
- **Hard Gates before Step D (ALL required):**
  1. **GGUF & Seed Staging (real files or hardlinks inside `/srv/noevia-models/models/`):**
     - Currently the GGUFs live in `/srv/noevia-models/candidates/hf-downloads/` (outside `/srv/noevia-models/models/`); symlinks pointing outside `/models` fail inside the container.
     - Both `/srv/noevia-models/models` and `/srv/noevia-models/candidates/hf-downloads` are on `/dev/nvme1n1p1` (device `66305`, `121 GiB` free), so **hardlinks (`ln`)** work with zero extra disk usage:
       - `/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-0000{1,2}-of-00002.gguf`
       - `/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next/MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf`
       - `/srv/noevia-models/candidates/hf-downloads/qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf`
     - Copy `/srv/noevia-models/b50-scratch/speed5/flashnext-0300-hot.tsv` (`sha256:9863f27ac1eeac3e1ee84cf428962f53302188be64eae052d6724f11eaa37b1f`) into `/srv/noevia-models/config/llamacpp/flashnext-0300-hot.tsv` and record `sha256sum` for every staged GGUF.
     - Confirm `noevia-inference-model-loader-1` (`GPU_VRAM=noevia-inference-llama-1:6`, RW `/config/models.ini`) does not reject or overwrite the new preset sections.
  2. **Re-run Parity & Quality Gates at Actual Production Config vs `:5f60181-master`:**
     - Re-run `34a` (Flash-Next 49K) at `LLAMA_MOE_CACHE_DEV_MIB=6800,3800` / `--moe-cache-mib 10600` (not `7400,3800` / `11200`) against `:5f60181-master` with logit-margin/top-k or perplexity verification.
     - Re-run `34b` (27B 49K) against `:5f60181-master` with fixed prompt counts (`rc=0`, not `rc=1 DIFF_REF` against older `speed-r5-ae`) and logit-margin/top-k or perplexity verification.
     - Measure quality with the needle-recall set (`34c` 128K `9/10`, `34e` 233K `9/10`) plus a small quality/PPL set.
  3. **27B `np=2` VRAM Gate:** `27B np=2` was never tested on `speed-r5-as`, and `np=1` already hit `15,362 MiB` (only `138 MiB` under the `15,500 MiB` cap). Must pass a `27B np=2` test at `<= 15,500 MiB` GPU0 (or ship 27B at `parallel = 1`).
  4. **`--fit on` vs `--tensor-split`:** `34d3` confirmed `--tensor-split` disables `--fit on` in llama.cpp; verify exact VRAM fit margins manually for every `tensor-split` preset.
  5. **Classifier / Decider 1.5 s Gate Resolution:** On `speed-r5-al` (`RESULT-neon.md:989,992`), a short classifier call during a 49K prefill on the SAME container took **`36.90 s`** (Flash-Next) and **`65.29 s`** (27B), whereas Noevia falls back at `1.5 s`. Before Step D ships, either (a) implement a real preemption fix that meets `<= 1.5 s` under 49K prefill, or (b) obtain explicit overseer sign-off on a verified routing mitigation (e.g., keeping all classifier/decider calls on dedicated `laya`/`kev` containers and never routing them to `llama-1` during 49K prefill).

---

## 3. Honest Parity, Speed & Rehearsal Evidence

### 3.1 Step A Router-Mode All-11-Preset Verification (`35d`, `master` vs `speed-r5-as`, ZERO new flags)
Measured on `engine2-rehearsal-llama-1` (GPU0, `32g`, exact copy of live `models.ini`, `--models-max 1`, `seed=42, temp=0`, `logprobs=true, top_logprobs=5`):

| Preset in `models.ini` | Type | Token Match (`new` vs `master`) | Max Logprob Diff | `master` `pp / tg` | `speed-r5-as` `pp / tg` | Vision / Tool / Decider | Verdict |
|---|---|---|---|---|---|---|---|
| `Qwen3.5-4B-UD-Q8_K_XL` | GPU chat + mmproj | **48/48 exact** | `0.0164` | `214.2 / 57.2` | `218.5 / 56.0` | Vision exact, tool `n=1`, decider `0.248s -> 0.244s` | **PASS** |
| `Qwen3.5-9B-UD-Q4_K_XL` | GPU chat + mmproj | **48/48 exact** | `0.0210` | `198.5 / 68.1` | `211.4 / 66.2` | Vision exact, tool `n=1`, decider `0.235s -> 0.236s` | **PASS** |
| `gemma-4-E4B-it-qat-UD-Q4_K_XL` | GPU chat + mmproj | **48/48 exact** | `0.0612` | `249.5 / 53.4` | `249.8 / 52.1` | Vision exact, tool `n=1`, decider `0.244s -> 0.244s` | **PASS** |
| `gemma-4-12b-it-qat-q4_0` | GPU chat + mmproj | **48/48 exact** | `0.0734` | `63.5 / 24.1` | `66.4 / 24.2` | Vision exact, tool `n=1` | **PASS** |
| `nomic-embed-text-v1` | Embedding (768-d) | `cos_sim=0.99973854` | `max_abs=2.69e-3` | `0.48s wall` | `0.54s wall` | N/A | **PASS** |
| `qwen3-reranker-0.6b-q8_0` | Legacy (live on `rerank-1`) | Exact text match | N/A | `1.05s wall` | `1.16s wall` | N/A | **PASS** |
| `embeddinggemma-2-Q8_0` | Legacy (live on `embed-1`) | HTTP 500 on both | N/A | N/A | N/A | Live on `embed-1` | **N/A (matches master)** |
| `gemma-4-26B_q4_0-it-Vulkan` | GPU+CPU MoE | `7/24` (tie flip @tok 5: `-0.87/-1.25` vs `-0.97/-1.17`) | `0.4420` | `47.0 / 24.7` | `46.4 / 24.2` | N/A | **WATCH (tie flip)** |
| `Qwen3.6-35B-A3B-UD-Q4_K_XL` | CPU-only MoE | **`0/24` — NaN logits (`['$', None]`)** | `NaN` | `16.4 / 12.8` | `21.3 / 12.6` | N/A | **FAIL (BLOCKER)** |
| `Qwen3.6-35B-A3B-UD-Q4_K_XL-Vulkan` | GPU+CPU MoE | `8/24` (tie flip @tok 8) | `0.2072` | `123.5 / 34.4` | **`82.4 / 20.5 (-40.5% tg)`** | N/A | **FAIL (BLOCKER)** |
| `gemma-4-26B_q4_0-it` | CPU-only MoE | `11/24` (tie flip @tok 5) | `0.3066` | `106.9 / 22.9` | **`37.1 / 17.3 (-24.2% tg)`** | N/A | **FAIL (BLOCKER)** |

### 3.2 Parity Tolerance (Honest Statement — No "Exact F32 Parity" Claim)
- SYCL floating-point reduction order and fused kernels (`FA_DPAS_F16`, etc.) do **not** guarantee bitwise token identity across runs or against `master`:
  - `34a` (Flash-Next 49K, `speed-r5-as` vs `master`): `0/3` exact hashes (diverged at tokens `21, 1, 12`, including special token `248068 -> 760` without a logit-margin/PPL check).
  - `34b` (27B 49K, `speed-r5-as`): exited `rc=1` (`DIFF_REF` prompt-count mismatch), matched `36/64` tokens against older `speed-r5-ae` (not `master`); `FA_DPAS_F16` diverges at token 37; hashes drift run to run.
  - `34f` (27B 194K Split-KV): `12.77 tg` in `34f` was caused by a transient host load spike (`27.56`) during decode; Neon #6's clean quiet-host re-measure (`35a` base arm) achieved **`278.40 pp / 16.03 tg`** (`ms/pass 145.91`, `rows=3 wall 130.41 ms`, `MATCH_REF 256/256 sha fdce34e2ea12`) vs `27d2` (`16.24 tg / 129.0 ms`) — **zero regression**.
- Quality on long-context models is gated by the recall benchmark (`34c` 128K `9/10`, `34e` 233K `9/10`) **plus** logit-margin / top-k logprob / perplexity checks.

### 3.3 Rehearsed Swap & Rollback Timing (`35c`, `engine2-rehearsal-llama-1`, GPU0)
Rehearsed end-to-end with `/home/sebastian/noevia-work/handoff-local/flips/engine2-speed-r5-as/engine2.sh` (`apply` and `rollback` only — no `up` verb) on `engine2-rehearsal-llama-1` using an exact copy of live `models.ini` and `OLD = c851866569a3`, `NEW = 394917c96707`:

| Phase | Command | Exit Code | Measured Time (Rehearsal, 5 s healthcheck) | Breakdown | Production Estimate (30 s healthcheck) |
|---|---|---|---|---|---|
| **Apply** | `bash engine2.sh rehearsal.conf apply` | `0` (`APPLY PASS`) | **11 s** | `0 s` compose up, `5 s` healthy, `0 s` `diff_inspect.py` (`none`), `5 s` `Qwen3.5-4B-UD-Q8_K_XL` load + oracle `'19'` | **~35–45 s** (+ `app.cjs` canary `~60–120 s`) |
| **Rollback** | `bash engine2.sh rehearsal.conf rollback` | `2` (`ROLLBACK OK`) | **11 s** | `0 s` sha256-verified compose + `models.ini` restore, `0 s` compose up, `5 s` healthy, `5 s` `Qwen3.5-4B-UD-Q8_K_XL` cold load + oracle `'19'` (`gemma-4-E4B` cold load: `3–5 s`) | **~35–45 s** (4B/E4B load); **~60–90 s** (larger model load) |

---

## 4. Rollout & Rollback Kit (`/home/sebastian/noevia-work/handoff-local/flips/engine2-speed-r5-as/`)

Saved BEFORE files and `SHA256SUMS.before` (verified against live `/srv/noevia-inference/` and `/srv/noevia-models/config/llamacpp/` on 2026-11-26):
- `compose.models.yaml.before`: `4c248f2abb0d35152d454ff9001e6cf3c3a8fd8a5f49e2b1d4552666dfb6f43f`
- `models.ini.before`: `2768e68ce5f47f794f45ffd504b1aa045fbde41a330b75b493cf0a47dd2f158f`
- `models-before.txt`: `f4f77ca5cec2daf1ef19c738b5d181f1fc94db1c19b6162c4c03e919733cbea7`
- `OLD` image digest: `sha256:c851866569a380f29e715d398bc413fff59dc7c0c38622b0a4c3ccbd449c18a2` (`autoengine-llama:5f60181-master`)
- `NEW` image digest (update to rebuilt digest once Step A blocker is fixed): `sha256:394917c96707370bda64a33aa2a2d9a4ce3cc04ecf07afac396a868cbb5ed73d`

**Supported verbs (matches `engine1.sh`):**
- Apply: `bash /home/sebastian/noevia-work/handoff-local/flips/engine2-speed-r5-as/engine2.sh /home/sebastian/noevia-work/handoff-local/flips/engine2-speed-r5-as/prod-stepA.conf apply`
- Rollback: `bash /home/sebastian/noevia-work/handoff-local/flips/engine2-speed-r5-as/engine2.sh /home/sebastian/noevia-work/handoff-local/flips/engine2-speed-r5-as/prod-stepA.conf rollback`

`engine2.sh` enforces: global `flock` on fd 9, `setsid` phase isolation + monotonic deadline, preflight check that `OLD` is `healthy 0` and live `compose.models.yaml` + `models.ini` + `models-before.txt` match `SHA256SUMS.before`, automatic rollback on any apply/canary failure, and sha256-verified restoration of BOTH `compose.models.yaml` and `models.ini` on rollback.

---

## 5. Maintenance Window Order, Verification & Auto-Rollback Triggers

### 5.1 Window Order (Once Step A Blocker Is Cleared & Overseer Issues GO)
1. **Notice & Blackout Check:** Overseer posts **`>= 1 h` advance notice** and explicit **GO** after re-review. Confirm window does NOT overlap **`07:20–09:30Z`**, **`04:05–04:25 America/New_York`**, or any Noevia release/flip window.
2. **Pause Eval Queue:** Set `~/noevia-work/evals/queue/PAUSE` and confirm `evalq status` shows zero running jobs and zero lock holders.
3. **Verify Saved Checksums:** Confirm `sha256sum -c SHA256SUMS.before` and verify live `/srv/noevia-inference/compose.models.yaml` and `/srv/noevia-models/config/llamacpp/models.ini` match.
4. **Start `OLD` Container (Precondition):** Because `noevia-inference-llama-1` is intentionally offline between windows, `b50-manager` starts `noevia-inference-llama-1` on `OLD` (`5f60181-master`) and confirms `healthy 0`. (`engine2.sh apply` refuses if `OLD` is not `healthy 0`.)
5. **Manager Applies:** Manager runs `bash engine2.sh prod-stepA.conf apply` (recreates container, runs `diff_inspect.py`, runs `canary.sh` including model list check, `Qwen3.5-4B` oracle, `nomic-embed-text-v1` 768-d check, Noevia `app/app.cjs` [thinking, vision, project tool read, TEI rerank], `cowork-web-1` healthy, and `cowork-diary-1` -> `llama:8080/health` relay).
6. **Overseer Verification & 30-Min Watch:**
   - Web health (`cowork-web-1` healthy, `https://noevia.daserver.work` OK).
   - One native chat turn returning HTTP 200.
   - Classifier/decider timeouts `0` (including a decider call during a 49K prefill).
   - One Diary answer grounded & coherent.
   - One tool turn returning valid `tool_calls`.
   - Watch **30 min** (`/health`, `/metrics`, GPU0 VRAM, `docker logs --tail 50 noevia-inference-llama-1`) before clearing `evals/queue/PAUSE` (or stopping `llama-1` per manager window policy).

### 5.2 Auto-Rollback Triggers (Immediate `engine2.sh prod-stepA.conf rollback`)
Trigger immediate rollback if **ANY** of the following occurs:
1. Container does not become `healthy` within the time budget (`240 s` health wait / `600 s` apply budget) or restarts (`RestartCount > 0`).
2. Model load failure or any unexpected non-200 HTTP response *(expected `"no model"` HTTP 400s while router mode is actively reloading a model are NOT a fault)*.
3. Classifier/decider call latency `> 1.5 s` or any timeout.
4. Decode or prefill speed drops `> 15%` below `master` baseline on a quiet host.
5. Any GPU, memory, SYCL, Level Zero, or `GGML_ASSERT` error in container logs.
6. Peak GPU0 VRAM exceeds **`15,500 MiB`**.
7. Any empty, NaN, garbled, or malformed tool-call output.
