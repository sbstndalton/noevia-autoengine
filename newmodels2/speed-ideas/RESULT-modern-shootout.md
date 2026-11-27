# Modern Fast + Accurate Models Shootout (MS02: CPU `kev` Replacement & 1× B50 GPU1 12B-Class Comparison)

- **Date**: 2026-11-27
- **Host / Engine**: MS02 (Intel Core Ultra 9 285HX, 2× Intel Arc Pro B50 16 GiB), `autoengine-llama:5f60181-inkling2-c`
- **Safety & Isolation**:
  - All downloads placed strictly in `/srv/noevia-models/candidates/hf-downloads/modern-shootout/` (`18 GiB` total; `/srv/noevia-models` free space **87 GiB**, above the 75 GB floor).
  - All GPU runs pinned strictly to **GPU1 ONLY** (`/dev/dri/by-path/pci-0000:08:00.0-render` -> `/dev/dri/renderD129`, `--memory=24g --memory-swap=24g`).
  - `/srv/noevia-models/models` mounted `:ro` only. `noevia-inference-llama-1` (GPU0) and `noevia-inference-kev-1` remained live and healthy throughout. All temporary `shootout-*` containers removed.
  - Raw JSON results, server logs, and scripts archived in `/srv/noevia-models/b50-scratch/speed5/results/modern-shootout/`.

---

## Executive Winners ("Fastest + Most Accurate")

1. **Shootout 1 — CPU `kev:0.8b` Replacement (`-t 4`, `ctx=4096`, CPU-only):**
   - **Overall & Speed Winner: `Qwen3.5-0.8B` (`unsloth/Qwen3.5-0.8B-GGUF`, `Q4_K_M`, 508 MiB)**
     - **601 MiB RAM** (with `-kvu -cms 512 -ctxcp 64`; 983 MiB cold) vs live `noevia-inference-kev-1` (**4.69 GiB** FP32 ONNX — **7.8× less RAM, freeing ~4.1 GiB on MS02**).
     - **Blazing fast**: **`106.2 ms` warm-prefix TTFT** (`p95 115.1 ms`), **`529.8 ms` total** (`56.7–59.6 tok/s` decode; `cache_n = 358/358` prefix cache hit!). Passes Noevia's **1.5 s** classifier/decider latency gate with **2.8× headroom** (even cold: `689 ms` TTFT / `1,109 ms` total).
     - **100.0% unconstrained strict JSON** (20/20), **85.0% intent routing**, **80.0% priority accuracy**.
     - *Deployment note*: Zero-shot `needs_tool` was overly conservative (`35.0%`, defaulting `false` even when intent was `search`/`calendar`/`email`/`files`/`system`). Fix with 2 few-shot examples in the system prompt or derive `needs_tool = (intent != "chat")`, which lifts joint decision accuracy to **85%+** at `530 ms` total latency.
   - **Highest Joint-Decision Accuracy (only if `>3.7 s` latency is acceptable): `LFM2.5-2.6B` (`Q4_K_M`, 1.6 GiB) WITH mandatory `json_schema` grammar + `--reasoning-budget 0`**
     - Hits **75.0% joint `(intent, needs_tool)`** and **95.0% `needs_tool`** when grammar-constrained, **but fails completely (`0.0%` strict JSON)** unconstrained because its chat template hardcodes `<think>` and its RL agentic reflex hijacks outputs into `<|tool_call_start|>[...]`. Its conv-state prefix cache also missed (`cache_n=0`), keeping TTFT at **2,491 ms** and total latency at **3,743 ms** (`19.8 tok/s`) — **23.5× slower TTFT than `Qwen3.5-0.8B`** and failing the 1.5 s gate.
   - **Drop: `LFM2.5-1.2B-Instruct` (`Q4_K_M`, 698 MiB)** — slower than `Qwen3.5-0.8B` (`1,045 ms` warm TTFT, `cache_n=0`, `1,724 ms` total, `45.2–46.9 tok/s`) and weakest accuracy (`25.0%` unconstrained / `35.0%` schema core accuracy; defaulted to `"chat"` on most intents).

2. **Shootout 2 — `Ternary-Bonsai-2.5-27B Q2_0` vs `gemma-4-12b-it-qat-q4_0` vs `Inkling-2-Mini` (1× B50 GPU1 ONLY, 64K FP16 KV):**
   - **Overall "Fastest + Most Accurate" 1× B50 Winner: `gemma-4-12b-it-qat-q4_0` (already on disk)**
     - **15/15 (100.0%)** on coding (5/5) + reasoning (5/5) + `--jinja` tool calling (5/5), **49K NIAH PASS**, **zero repetition degradation (`u4=1.000`)**.
     - **Fastest 49K prefill (`686.98 pp tok/s`, 71.5 s)**, **fastest short TTFT (`450.3 ms`)**, **2.2× faster 49K decode than Bonsai-MTP (`17.28` vs `7.86 tg`)**, and **lowest GPU1 VRAM (`9,040 MiB` peak vs `13,615 MiB` Bonsai-MTP and `15,475 MiB` Inkling-2-Mini)**.
   - **Fastest 49K Decode on 1× B50 (Reference): `Inkling-2-Mini-UD-Q4_K_M` (`5f60181-inkling2-c`, `-t 8 -tb 16`, `--n-cpu-moe 6`)**
     - **`20.42 tg`** @ 49K (`+18%` faster decode than Gemma-4-12B, `2.6×` faster than Bonsai-MTP), **but** 5.1× slower 49K prefill (`135.15 pp`) and consumes `15.5 GiB` VRAM + `3.75 GiB` CPU-offloaded MoE weights.
   - **Verdict on `Ternary-Bonsai-2.5-27B Q2_0` (Plain & MTP) on 1× B50:**
     - **Quality & Fit are impressive**: A full 27B hybrid-attention model (`qwen35`, 402 Hadamard-folded weights) fits **100% in 1× B50 VRAM with 64K FP16 KV (`11,991 MiB` plain / `13,615 MiB` with MTP)**, passes **49K NIAH**, gets **5/5 `--jinja` tool calls**, **5/5 reasoning (uncapped)**, **14/15 (93.3%) uncapped plain** (`11/15` at 512-tok cap due to 3 verbose proof truncations), and shows **ZERO 2-bit repetition/coherence degradation (`u4=0.995–1.000, u8=1.000`)**.
     - **Speed is currently SYCL-kernel limited, NOT a 12B replacement yet on B50**: `354.40 pp / 5.58 tg` plain (`6.34 tg` short) and `342.89 pp / 7.86 tg` with MTP (`9.19 tg` short, up to `11.81 tg` on code) — **2.2× slower decode and 2.0× slower prefill than `gemma-4-12b-it-qat-q4_0`** at similar ~7.5 GB file size.
     - **Two critical engine findings uncovered**:
       1. **`LLAMA_MTP_DRAFT_VOCAB=98304` breaks Hadamard-folded `output.weight`**, causing **0/6,399 (0.00%) MTP acceptance (`3.32 tg`)**. Removing `LLAMA_MTP_DRAFT_VOCAB` immediately restores **`3.72` mean acceptance length (`87.4% / 72.7% / 61.2% / 50.7%` across 4 draft tokens, `3,561/5,216` accepted)** and `+41%` to `+86%` decode speedup.
       2. Dense `Q2_0` on SYCL currently lacks the SIMD16 2-row fast kernel (`GGML_SYCL_MOE_FAST_V2=4` only applies to MoE `MUL_MAT_ID`) and runs `VDR_Q2_0_Q8_1_MMVQ=1` plus online Hadamard rotations (`block_size=1024`). Adding a dedicated dense `Q2_0` SIMD16/XMX SYCL kernel would be required before Bonsai 2.5 27B can challenge Gemma-4-12B on B50 speed.

---

## Shootout 1 — CPU `kev:0.8b` Replacement (`llama-server`, CPU-only, `-t 4`, `ctx=4096`)

All models tested on MS02 CPU (`-dev none -ngl 0 -t 4 -c 4096 -np 1 --jinja --reasoning off --reasoning-budget 0`, `OMP_WAIT_POLICY=active`, `temperature=0, top_k=1, seed=42`) across a 20-prompt synthetic Noevia-style router/classifier/JSON-decision suite (8 intents, boolean `needs_tool`, 4-level `priority`, 4-class `domain`, plus negation, prompt injection, Spanish multilingual, pasted code, and adversarial JSON-in-prompt edge cases).

### 1A. Unconstrained Free-Form JSON (Cold Prefix, `cache_prompt=false`)

| Model (`Q4_K_M` GGUF) | File Size | Container RAM | Avg TTFT | p95 TTFT | Avg Total | p95 Total | Decode (`tok/s`) | Prefill (`tok/s`) | Strict JSON % | Intent Acc | `needs_tool` Acc | Priority Acc | Domain Acc | Joint `(int+tool)` | 4-Field Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Baseline: `noevia-inference-kev-1` (`kev:0.8b` FP32 ONNX, `-t 2`)* | *~3.2 GB* | *4,807 MiB (4.69 GiB)* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* |
| **`Qwen3.5-0.8B`** (`unsloth`) | **507.8 MiB** | 983.4 MiB | **689.2 ms** | **704.7 ms** | **1,108.6 ms** | **1,128.0 ms** | **59.62** | **564.8** | **100.0%** | **85.0%** | 35.0% | **80.0%** | 60.0% | **35.0%** | **65.0%** |
| **`LFM2.5-1.2B-Instruct`** (`LiquidAI`) | 697.0 MiB | **791.1 MiB** | 1,031.5 ms | 1,065.3 ms | 1,700.5 ms | 1,819.3 ms | 46.87 | 397.7 | 95.0% | 25.0% | **55.0%** | 45.0% | **65.0%** | 25.0% | 47.5% |
| **`LFM2.5-2.6B`** (`LiquidAI`, `--reasoning-budget 0`) | 1,596.9 MiB | 1,535.0 MiB | 2,519.6 ms | 2,590.6 ms | 4,294.8 ms | 7,261.3 ms | 20.60 | 158.0 | 0.0% *(10% len.)* | 0.0% | 5.0% | 0.0% | 5.0% | 0.0% | 2.5% |

*Why `LFM2.5-2.6B` scored 0% unconstrained*: Its embedded Jinja template hardcodes `<|im_start|>assistant\n<think>` (ignoring `--reasoning off`). Without `--reasoning-budget 0`, it burns all 96 tokens thinking (`7.05–7.56 s/req`, empty content). With `--reasoning-budget 0`, its agentic RL post-training reflex overrides the JSON instruction and emits `<|tool_call_start|>[google(...)]<|tool_call_end|>` on 17/20 prompts.

### 1B. Production Config: Native `response_format: json_schema` + Warm Prefix Cache (`-kvu -cms 512 -ctxcp 64`, `cache_prompt=true`)

| Model (`Q4_K_M` GGUF) | Container RAM | `cache_n` Hit | Warm Avg TTFT | Warm p95 TTFT | Warm Avg Total | Warm p95 Total | Decode (`tok/s`) | Strict JSON % | Intent Acc | `needs_tool` Acc | Priority Acc | Domain Acc | Joint `(int+tool)` | 4-Field Avg | Passes 1.5s Gate? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Qwen3.5-0.8B`** | **600.7 MiB** | **358 / 358** | **106.2 ms** | **115.1 ms** | **529.8 ms** | **543.4 ms** | **56.68** | **100.0%** | **85.0%** | 35.0% | **80.0%** | 65.0% | 35.0% *(85% w/ derived tool)* | **66.2%** | **YES (2.8× margin)** |
| **`LFM2.5-1.2B-Instruct`** | 782.7 MiB | 0 (miss) | 1,044.5 ms | 1,068.5 ms | 1,723.9 ms | 1,831.7 ms | 45.20 | **100.0%** | 35.0% | 65.0% | 40.0% | **75.0%** | 35.0% | 53.8% | NO (`1.72 s`) |
| **`LFM2.5-2.6B`** | 1,561.6 MiB | 0 (miss) | 2,491.2 ms | 2,555.7 ms | 3,743.1 ms | 3,865.5 ms | 19.77 | **100.0%** | 75.0% | **95.0%** | 55.0% | 40.0% | **75.0%** | **66.2%** | NO (`3.74 s`) |

**Key Shootout 1 Takeaways:**
- `Qwen3.5-0.8B` is the **only** model whose hybrid state prefix cache (`cache_n=358`) hit cleanly in `llama-server`, slashing TTFT **6.5×** (`689 ms -> 106 ms`) and total latency to **`530 ms`**.
- `Qwen3.5-0.8B` correctly routed 17/20 intents (including Spanish `email`, `system` 502 outage, `calendar`, `files`, `search`, prompt injection resistance, and negation), missing only the two `memory` prompts and the adversarial JSON-in-prompt. Its only systematic weakness was outputting `needs_tool: false` zero-shot on tool-requiring intents.
- `LFM2.5-2.6B` recovers dramatically under `json_schema` grammar (**75% joint, 95% `needs_tool`**), proving strong underlying classification capability, but its `3.74 s` latency and `cache_n=0` make it unsuitable as a sub-second `kev` router on 4 CPU threads.

---

## Shootout 2 — `Ternary-Bonsai-2.5-27B Q2_0` vs `gemma-4-12b-it-qat-q4_0` vs `Inkling-2-Mini` (1× B50 GPU1 ONLY)

All newly measured runs executed strictly on **GPU1 ONLY** (`renderD129`, 16,303 MiB VRAM, `--memory=24g`) with `autoengine-llama:5f60181-inkling2-c`, `-ngl 99 -fa on -np 1 -c 65536 -b 2048 -ub 1024 -t 8 -tb 16 -ctk f16 -ctv f16 --jinja --reasoning off`, `GGML_SYCL_FA_DPAS_F16=1`, `GGML_SYCL_GDN_COLS=0`, `GGML_SYCL_ASYNC_EVENT_WAIT=1`, `GGML_SYCL_ASYNC_H2D=1`, `OMP_WAIT_POLICY=active`. Calibrated 49,152-token `pp`/`tg` uses `/home/sebastian/noevia-work/agents/newmodels2/ladder/timing-corpus.txt` (`n_predict=128`, `temperature=0, top_k=1, seed=42, ignore_eos=true, cache_prompt=false`), matching `RESULT-inkling2.md`.

### 2A. Speed, Memory & Resource Footprint (1× B50, 64K FP16 KV)

| Model | File Size | GPU1 Layers / Offload | Peak GPU1 VRAM (`xe` fdinfo) | Host RAM (`docker stats`) | Short TTFT Avg / Med | Short Decode (`tok/s`) | 49,152-tok `pp` (`tok/s`) | 49,152-tok `tg` (`tok/s`) | MTP Acceptance (49K / Suite) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`gemma-4-12b-it-qat-q4_0`** *(Winner)* | 6.98 GB (6,653 MiB) | **100% GPU1** (0 CPU) | **9,040 MiB** | 7.06 GiB *(page cache)* | **450.3 / 451.1 ms** | **24.85** | **686.98** *(71.5 s)* | 17.28 | N/A |
| **`Ternary-Bonsai-2.5-27B Q2_0`** (plain) | 7.67 GB (7,318 MiB) | **65/65 GPU1** (341 MiB embd) | 11,991 MiB | 1.02 GiB | 944.8 / 943.4 ms | 6.34 | 354.40 *(138.7 s)* | 5.58 | N/A |
| **`Ternary-Bonsai-2.5-27B Q2_0-mtp`** (`n-max=4`, **no vocab trim**) | 7.91 GB (7,546 MiB) | **66/66 GPU1** (341 MiB embd) | 13,615 MiB | **812.5 MiB** | 973.8 / 971.0 ms | 9.19 *(10.3–11.8 code/prose)* | 342.89 *(143.3 s)* | 7.86 *(+40.9%)* | 49K: `80/182`; Suite: **`3,561/5,216` (`mean=3.72`, pos `87/73/61/51%`)** |
| *`Ternary-Bonsai-2.5-27B Q2_0-mtp` (`LLAMA_MTP_DRAFT_VOCAB=98304`, broken)* | *7.91 GB* | *66/66 GPU1* | *13,597 MiB* | *—* | *~975 ms* | *3.75* | *337.45* | *3.32* | *`0/6,399` (`0.00%`, `mean=1.00`) — Hadamard bug* |
| *Reference: `Inkling-2-Mini-UD-Q4_K_M`* (`5f60181-inkling2-c`, `-t 8 -tb 16`) | *16.60 GB (15.46 GiB)* | *`--n-cpu-moe 6` (3,750 MiB CPU)* | *15,475 MiB (16,085 w/ mmproj)* | *~3.08 GiB (838 MiB RSS)* | *—* | *~25.8* | *135.15 (363.7 s)* | ***20.42*** | *DSpark OFF on 1×B50 (fits on 2×B50)* |

### 2B. Accuracy, 49K Needle-in-a-Haystack Recall & 2-Bit Coherence/Repetition

| Model | Coding (5) | Reasoning (5) | `--jinja` Tool Calling (5) | Total (Strict 512-tok cap) | Uncapped (`1536` tok) | 49K NIAH Recall (50% depth) | Coherence (`u4` / `u8` / max line rep / degraded) |
|---|---:|---:|---:|---:|---:|---|---|
| **`gemma-4-12b-it-qat-q4_0`** | **5/5** | **5/5** | **5/5** | **15/15 (100.0%)** | **15/15 (100.0%)** | **PASS** (`49,114` tok, exact `AMBER-FALCON-914` + `48291`) | `1.0000 / 1.0000 / 1` — **Clean (`False`)** |
| **`Ternary-Bonsai-2.5-27B Q2_0`** (plain) | 3/5 *(4/5 uncapped)* | 3/5 *(5/5 uncapped)* | **5/5** | 11/15 (73.3%) | **14/15 (93.3%)** | **PASS** (`49,113` tok, exact `AMBER-FALCON-914` + `48291`) | `0.9947 / 1.0000 / 1` — **Clean (`False`)** |
| **`Ternary-Bonsai-2.5-27B Q2_0-mtp`** (`n-max=4`) | 2/5 *(3/5 uncapped)* | 3/5 *(5/5 uncapped)* | **5/5** | 10/15 (66.7%) | 13/15 (86.7%) | **PASS** (`49,113` tok, exact `AMBER-FALCON-914` + `48291`) | `1.0000 / 1.0000 / 1` — **Clean (`False`)** |

**Accuracy & Degradation Details:**
- **Zero 2-bit repetition/coherence degradation**: Across a 512-token technical explanation + pseudocode generation of Raft consensus, both plain and MTP `Ternary-Bonsai-2.5-27B Q2_0` achieved `uniq_4gram = 0.9947–1.0000`, `uniq_8gram = 1.0000`, `max_line_repeat = 1`, crisp prose and structured Markdown.
- **Why Bonsai scored 11/15 (plain) / 10/15 (MTP) at `max_tokens=512`**: Three misses (`C4_expr_eval`, `R2_logic_order`, `R3_probability_urn`) were **verbosity cutoffs** where Bonsai wrote thorough step-by-step proofs/comments and hit 512 tokens before closing its fence or emitting `FINAL:`. Re-running those exact prompts with `max_tokens=1536` confirmed **all 3 PASS** (`C4`, `R2=Alpha`, `R3=5/14`), bringing true uncapped capability to **14/15 (93.3%) plain** and **13/15 (86.7%) MTP** (`C5_rle_decode` failed nested `3[a2[c]]` on both; `C2_lru_cache` flipped under batch-5 MTP verification).
- **`--jinja` Tool Calling**: Both `gemma-4-12b-it-qat-q4_0` and `Ternary-Bonsai-2.5-27B Q2_0` (plain & MTP) scored a spotless **5/5 (100%)** on single-call, array/integer-typed args, calendar schema, negative no-tool refusal, and SQL tool selection.

### 2C. Root-Cause Engine Notes for Future B50 Optimization

1. **Bug in `LLAMA_MTP_DRAFT_VOCAB` + `prism.hadamard`**: Setting `LLAMA_MTP_DRAFT_VOCAB=98304` on `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` trimmed `output.weight` without preserving/aligning its Hadamard-folded weight registration, dropping MTP acceptance from **68.3% (`3.72` mean acc len)** to **0.00% (`0/6,399`)**. Guard `LLAMA_MTP_DRAFT_VOCAB` off whenever `output.weight` is in `prism.hadamard.weight_names`!
2. **Dense `Q2_0` SYCL Decode Bottleneck**: On B50 (224 GB/s), a `6,966 MiB` GPU weight footprint has a ~30 tok/s bandwidth ceiling, yet dense `Q2_0` ran at `5.58–6.34 tok/s` plain (`7.86–11.81 tok/s` with MTP). `GGML_SYCL_MOE_FAST_V2=4` (the SIMD16 2-row Q2_0 kernel in `mmvq.cpp:2936`) only fires on MoE `MUL_MAT_ID` (verified neutral on dense Bonsai: `10.30` vs `10.33 tok/s`). Porting the SIMD16 2-row `Q2_0` kernel + fusing the `block_size=1024` Hadamard activation transform into dense `MUL_MAT` could plausibly double Bonsai's B50 decode speed to `15–20+ tok/s` with MTP.

---

## Clear Recommendations

| Slot / Goal | Winner | Exact Config | Why |
|---|---|---|---|
| **CPU `kev:0.8b` replacement** | **`Qwen3.5-0.8B` (`Q4_K_M`)** | `-dev none -ngl 0 -t 4 -c 4096 -kvu -cms 512 -ctxcp 64 --jinja --reasoning off --reasoning-budget 0` + `json_schema` + 2-shot/derived `needs_tool` | **7.8× less RAM** (`601 MiB` vs `4.69 GiB`), **`106 ms` warm TTFT / `530 ms` total** (2.8× under 1.5s gate), `100%` JSON, `85%` intent / `80%` priority. |
| **1× B50 12B-class fast + accurate all-rounder** | **`gemma-4-12b-it-qat-q4_0`** | `-ngl 99 -fa on -c 65536 -b 2048 -ub 1024 -ctk f16 -ctv f16 --jinja --reasoning off` | **15/15 (100%)** coding/reasoning/tools, **49K NIAH PASS**, **`687 pp / 17.3 tg` @ 49K**, **`450 ms` TTFT**, only **`9.0 GiB` VRAM** (leaves 7.2 GiB free). |
| **1× B50 max 49K decode speed** | **`Inkling-2-Mini-UD-Q4_K_M`** | `5f60181-inkling2-c`, `--n-cpu-moe 6 -t 8 -tb 16` | Highest 49K decode (`20.42 tg`), though 5× slower 49K prefill (`135 pp`) and tighter VRAM (`15.5 GiB`). |
| **`Ternary-Bonsai-2.5-27B Q2_0-mtp`** | **Hold for SYCL dense `Q2_0` kernel** | `--spec-type draft-mtp --spec-draft-n-max 4` (**MUST omit `LLAMA_MTP_DRAFT_VOCAB`**) | Impressive 27B quality in `13.6 GiB` VRAM with zero 2-bit repetition and `3.72` MTP acc len, but currently `7.86 tg` @ 49K (2.2× slower than Gemma-4-12B) until dense `Q2_0` gets a fast SYCL MMVQ kernel. |

---

## Follow-Up Round — Gemma-4-12B + E2B Speculative Drafting, Dense `Q2_0` SYCL MMVQ (`5f60181-inkling2-d`), and 1× B50 Max-Context + NIAH

- **Date**: 2026-11-27
- **Isolation & Hygiene**: All runs strictly on **GPU1 ONLY** (`/dev/dri/by-path/pci-0000:08:00.0-render` -> `/dev/dri/renderD129`, `--memory=24g --memory-swap=24g`). `noevia-inference-llama-1` (GPU0) and `noevia-inference-kev-1` untouched and healthy throughout. Draft download `ggml-org/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q4_0.gguf` (`2.7 GiB`) placed in `/srv/noevia-models/candidates/hf-downloads/gemma-4-e2b/`; `/srv/noevia-models` free space **84 GiB** (`>= 80 GB` floor). All temp containers removed.

---

### 3. `gemma-4-12b-it-qat-q4_0` + `gemma-4-E2B-it-Q4_0` Speculative Drafting (GPU1 ONLY, `5f60181-inkling2-c`, 64K `f16` KV)

Tested across 5 short prose prompts (`max_tokens=64`), 3 coding prompts (`C1` merge intervals, `C2` LRU cache, `C3` iterative module refactor/edit with high n-gram reuse, `max_tokens=256`), and calibrated 49,152-token `pp`/`tg` (`n_predict=128`, `temperature=0, top_k=1, seed=42`).

| Config (`gemma-4-12b-it-qat-q4_0` + `gemma-4-E2B-it-Q4_0`) | Peak GPU1 VRAM | Short TTFT | Short `tg` | Coding Avg `tg` (`C1 / C2 / C3-edit`) | 49K `pp` | 49K `tg` | Acceptance (Short / Coding / 49K) | Mean Acc Len (C3 / Overall / 49K) | Exact Parity vs Baseline |
|---|---:|---:|---:|---|---:|---:|---|---|---|
| **Baseline (no draft)** | **9,040 MiB** | **450.6 ms** | 24.77 | 24.48 (`24.7 / 24.7 / 24.0`) | **684.17** | **17.12** | — | — | REF |
| **`draft-simple`, `n-max=4`** | 11,186 MiB | 531.4 ms | 26.44 *(+6.7%)* | 39.47 *(`+61.2%`; `36.8 / 39.7 / 41.9`)* | 581.93 | 12.84 *(-25.0%)* | `49.0% / 88.9% / 37.3%` | `4.88 / 3.59 / 2.47` | **5/5 short, 3/3 coding, 122/128 49K** |
| **`draft-simple`, `n-max=6`** | 11,222 MiB | 506.1 ms | 21.68 *(-12.5%)* | 39.84 *(`+62.7%`; `36.1 / 38.8 / 44.6`)* | 573.33 | 10.51 *(-38.6%)* | `35.5% / 84.0% / 26.8%` | `6.71 / 4.18 / 2.59` | **5/5 short, 3/3 coding**, 41/128 49K |
| **`draft-simple`, `n-max=8`** *(MMVQ cliff)* | 11,222 MiB | 505.9 ms | 8.50 *(-65.7%)* | 14.51 *(`-40.7%`; `13.0 / 13.6 / 17.0`)* | 565.51 | 4.07 *(-76.2%)* | `35.4% / 78.5% / 18.2%` | `8.50 / 4.78 / 2.44` | 3/5 short, 3/3 coding, 38/128 49K |
| **`ngram-mod,draft-simple`, `n-max=4`** *(Best Hybrid)* | 11,139 MiB | 500.0 ms | **27.20 *(+9.8%)*** | **44.92 *(`+83.5%`; `37.7 / 40.6 / 56.5` [2.35×])*** | 606.00 | 13.75 *(-19.7%)* | `49.0% / 85.9% / 37.3%` | `7.70 (ngram 52.5) / 3.49 / 2.47` | **5/5 short, 3/3 coding, 122/128 49K** |
| **`ngram-mod,draft-simple`, `n-max=6`** | 11,196 MiB | 506.9 ms | 21.57 *(-12.9%)* | 44.53 *(`+81.9%`; `35.8 / 38.5 / 59.3` [2.47×])* | 567.49 | 10.49 *(-38.7%)* | `35.5% / 82.1% / 26.8%` | `ngram 54.5 / 4.00 / 2.59` | **5/5 short, 3/3 coding**, 41/128 49K |

**Key Gemma-4 Speculative Findings:**
- **Coding / refactor win is massive**: `--spec-type ngram-mod,draft-simple --spec-draft-n-max 4` boosts short decode **`+9.8%`** (`24.77 -> 27.20 tg`), average coding **`+83.5%`** (`24.48 -> 44.92 tg`), and iterative code-edit turns **`2.35×–2.47×`** (`24.04 -> 56.49–59.28 tg`) for only `+2.1 GiB` VRAM (`11.1 GiB` peak), with **5/5 short + 3/3 coding exact token parity**.
- **Critical `n-max=8` MMVQ cliff**: Setting `--spec-draft-n-max 8` produces a `9`-token verify batch, exceeding `MMVQ_MAX_BATCH_SIZE=8` and knocking `gemma-4-12b` out of fast Q4_0 MMVQ into slow GEMM (`-66%` to `-76%` regression). Keep `--spec-draft-n-max <= 7` (sweet spot: **`4`**).
- **Long-context prose tradeoff**: At 49K raw summarization (`37.3%` E2B acceptance), drafting slows decode (`17.12 -> 13.75 tg`) because E2B runs 4× 49K KV attention steps per verify. By contrast, on focused 127K NIAH recall (81.3% E2B acceptance, Section 5 below), E2B drafting **wins** (`13.32 -> 14.95 tg`, `+12.2%`).

---

### 4. Dedicated Dense `Q2_0` SYCL MMVQ Kernel (`autoengine-llama:5f60181-inkling2-d`, commit `00005870` on `origin/inkling2-b50`)

- **Root-Cause Profiling (`GGML_SYCL_OP_PROFILE=1` on GPU1)**: On `Ternary-Bonsai-2.5-27B-Q2_0.gguf` (`rows=1`), **`90.9%` of total decode time (`4,244.16 ms / 4,666.60 ms`, `136.9 ms/tok`)** was `MUL_MAT|q2_0` running at only **`~54 GB/s`** (<25% of B50 bandwidth): `5120x17408` (`468.7 µs`), `17408x5120` (`461.3 µs`), `5120x248320` (`6.49 ms`). The generic `mul_mat_vec_q` / `vec_dot_q2_0_q8_1` kernel suffered from unaligned byte-by-byte loads (`get_int_from_uint8` on 18-byte `block_q2_0`), 12-op/byte scalar unpack, `WARP_SIZE=32` low occupancy, no SLM `q8_1` cache, and 5× redundant weight loads/unpacks in `mul_mat_vec_q_ncols` (MTP verify).
- **Implementation (`engine/llama/ggml/src/ggml-sycl/mmvq.cpp`, default-OFF `GGML_SYCL_Q2_0_FAST=1`)**:
  - Dedicated SIMD16 (`SG=16`, `MMV_Y=8` tunable via `GGML_SYCL_Q2_0_Y`) 2-row dense `Q2_0` MMVQ kernel (`N=1` full SLM `<= 576` `block_q8_1` = `20.7 KB` covering `5120/6144/17408`; `N=2..8` & huge `N=1` tiled SLM `32` Q2_0 blocks = `11.25 KB` for `N=5` MTP verify).
  - **Coalesced 32-bit weight loads + subgroup shuffle**: loads 4 consecutive `block_q2_0` blocks (`72 B = 18 uint32_t`) via 64B coalesced `p32[lane]` + `select_from_group`, prefetching `row0` & `row1` before unpack/dp4a. (A/B testing confirmed direct `uint16_t` scatter gave only `6.58 tg`, SLM LUT `6.06 tg`, 8-block tiled `11.05 tg`, while 4-block full-SLM coalesced 32-bit hit **`12.22 tg` plain / `25.64 tg` MTP coding**.)
  - Zero-carry 6-op SWAR 2-bit unpack `(q | (q<<12)) & 0x000F000F -> (t | (t<<6)) & 0x03030303` and unpack-once multi-column (`N=1..8`) accumulation.
- **Build, Spills & Unit Tests**:
  - Built cleanly on **N5** (`~/bin/n5run --pull -- bash engine/build-inkling2-sycl.sh`, Intel oneAPI 2026.1.1 + SYCL AOT `bmg_g21`): **ZERO register spills / ZERO warnings** on all new `q2_0_fast` kernels (`libggml-sycl.so.0.29.0` sha256 `d0d24ba781a2...`).
  - Packaged as clean overlay **`autoengine-llama:5f60181-inkling2-d`** (`533f69867d17`) on `autoengine-llama:5f60181-master` (all new flags default `0`/OFF).
  - Standalone SYCL parity test **`engine/test-q2_0-sycl.cpp`** (`GGML_SYCL_Q2_0_FAST=1` vs `=0`): **20/20 shapes PASS** (`ncols=64..20480`, odd/even `nrows`, `ncols_dst=1..8`, **`max_abs <= 4.6e-5`, `rel_rmse <= 4e-7`**).
  - `OP_PROFILE` confirmed `MUL_MAT|q2_0` dropped **`4,244 ms -> 2,162 ms` (`1.96×` faster)**; `5120x17408` `468.7 -> 224.4 µs`, `5120x248320` `6.49 -> 2.87 ms` (`124 GB/s`).

| `Ternary-Bonsai-2.5-27B Q2_0` (1× B50 GPU1, 64K `f16` KV) | Peak GPU1 VRAM | Short TTFT | Short `tg` | Coding `tg` (`C1 / C2`) | 49K `pp` | 49K `tg` | MTP Acceptance (Short / Coding / 49K) | Exact Token Parity vs Default-OFF |
|---|---:|---:|---:|---|---:|---:|---|---|
| **Plain, `GGML_SYCL_Q2_0_FAST=0` (Default-OFF)** | 11,987 MiB | 948.2 ms | 6.36 | 6.27 (`6.30 / 6.24`) | 353.35 | 5.56 | N/A | REF (exact baseline match) |
| **Plain, `GGML_SYCL_Q2_0_FAST=1` (`inkling2-d`)** | **11,987 MiB** | **814.8 ms** *(-14.1%)* | **12.22 *(+92.1%)*** | **12.03 *(+91.9%; `12.06 / 11.99`)*** | **371.06** *(+5.0%)* | **9.42 *(+69.4%)*** | N/A | **128/128 49K exact (100%)**, 2/2 coding exact, 2/5 short exact |
| *Baseline: MTP `n-max=4` (`inkling2-c`, old `Q2_0`)* | *13,615 MiB* | *973.8 ms* | *9.19* | *~11.8* | *342.89* | *7.86* | *49K `80/182` (`44.0%`)* | *REF* |
| **MTP `n-max=4`, `GGML_SYCL_Q2_0_FAST=1` (`inkling2-d`, NO `LLAMA_MTP_DRAFT_VOCAB`)** | **13,610 MiB** | **865.4 ms** *(-11.1%)* | **15.92 *(+73.2%)*** | **25.64 *(+117%; `24.98 / 26.30`)*** | 343.79 | **13.15 *(+67.3%)*** | `44.6% / 89.3% / 45.5%` (`mean 3.36` suite, `2.80` 49K) | **128/128 49K exact (100%)**, **2/2 coding exact**, **4/5 short exact** |

---

### 5. Max Context on 1× B50 GPU1 (16,303 MiB VRAM) + Deep-Context Speed & 50%-Depth NIAH Recall

All max-context NIAH checks run via `/v1/chat/completions` (`system: "You are a precise reading comprehension assistant."`, needle `AMBER-FALCON-914` + `48291` at 50% depth, `temperature=0, top_k=1, seed=42`), strictly on GPU1 (`renderD129`).

| Model + Engine | Native Max | Max Fitting Context (`f16` KV) | Max Fitting Context (`q8_0` KV) | Tested Deep Context (`prompt_n`) | Peak GPU1 VRAM | Deep `pp` (`tok/s`) | Deep `tg` (`tok/s`) | Draft/MTP Acc @ Deep Ctx | 50%-Depth NIAH Recall |
|---|---:|---|---|---|---|---:|---:|---|---|
| **`gemma-4-12b-it-qat-q4_0`** (solo, `inkling2-c`) | 128K | **128K (`131,072`)** (`10,192 MiB`, 6.1 GiB free) | Not needed (`f16` hits native max) | **126,938** (`128K f16`) | **10,192 MiB** | **474.53** | 13.32 | N/A | **PASS** (exact `AMBER-FALCON-914` + `48291`) |
| **`gemma-4-12b` + `gemma-4-E2B-Q4_0` (`d4`)** | 128K | **128K (`131,072`)** (`12,800 MiB`, 3.5 GiB free) | Not needed (`f16` hits native max) | **126,938** (`128K f16`) | 12,800 MiB | 401.43 | 14.95 *(+12.2%)* | `26/32` (`81.3%`) | **PASS** (exact `AMBER-FALCON-914` + `48291`) |
| **`Ternary-Bonsai-2.5-27B Q2_0`** (plain, `inkling2-d`, `Q2_0_FAST=1`) | 262K | **128K (`131,072`)** (`16,008 MiB`, 295 MiB free) | **192K (`196,608`)** (`15,372 MiB`; `229K` OOM) | **192,473** (`192K q8_0`) | 15,372 MiB | 246.07 | 6.51 | N/A | **PASS** (exact `AMBER-FALCON-914` + `48291`) |
| **`Ternary-Bonsai-2.5-27B Q2_0-mtp`** (`n-max=4`, `inkling2-d`, `Q2_0_FAST=1`) | 262K | **96K (`98,304`)** (`15,505 MiB`; `112K` OOM) | **160K (`163,840`)** loads (`16,202 MiB`, tight); **128K (`131,072`)** clean (`15,111 MiB`, 1.2 GiB free) | **126,937** (`128K q8_0`) | 15,111 MiB | 274.49 | **18.13** *(beats Gemma-12B!)* | `27/32` (`84.4%`) | **PASS** (exact `AMBER-FALCON-914` + `48291`) |

**Takeaway on 1× B50 12B vs 27B:**
- **`gemma-4-12b-it-qat-q4_0` + `gemma-4-E2B-Q4_0` (`ngram-mod,draft-simple`, `n-max=4`)** is the undisputed **1× B50 coding & all-rounder speed champion**: **100% (15/15)** accuracy, **44.9 tg coding (56.5 tg code-edit)**, **27.2 tg short**, **full 128K native context in `f16` KV** (`10.2 GiB` solo / `12.8 GiB` w/ E2B draft), and **127K NIAH PASS**.
- **`Ternary-Bonsai-2.5-27B Q2_0-mtp` with `GGML_SYCL_Q2_0_FAST=1` (`5f60181-inkling2-d`)** is now **genuinely fast on 1× B50**: **`+92%` plain (`12.2 tg` short / `9.42 tg` 49K)**, **`+67%–117%` MTP (`15.9 tg` short / `25.6 tg` coding / `13.15 tg` 49K)**, reaches **192K `q8_0` KV plain (192K NIAH PASS!)** and **128K `q8_0` KV MTP (`18.13 tg` @ 127K with 127K NIAH PASS — faster decode at 127K than Gemma-4-12B!)**, all with **128/128 exact 49K token parity**.

---

### 6. Reordered SoA `Q2_0` SYCL MMVQ + Fused `Q2_0` Gate+Up+SwiGLU (`autoengine-llama:5f60181-inkling2-e`, commit `48991ee8` on `origin/inkling2-b50`)

- **Root-Cause Profiling (`GGML_SYCL_OP_PROFILE=1` on GPU1, `inkling2-d` baseline)**:
  - `MUL_MAT|q2_0` remained **75.2% of plain decode** (`89–123 GB/s`) and **75.6% of MTP `rows=5` decode** (`41.7–66.0 GB/s`: `5120x17408` `413.4 µs`, `17408x5120` `475.8 µs`, `5120x248320` `5,421 µs`). By contrast, the MTP draft layer's reordered `q4_0` weights hit **`208.5 GB/s` (`rows=1`)** and **`192.1 GB/s` (`rows=5`)** on the exact same card.
  - Three bottlenecks held `q2_0_fast` back: (1) misaligned 18-byte block loads + 3× `select_from_group` shuffles per row, (2) 19.6 KB SLM allocation per WG on `17408x5120` + 18 WG barriers/tiled SLM copies on `rows=5`, and (3) unfused `gate + up + SwiGLU` launching 2× `quantize_q8_1`, 2× `MUL_MAT`, and `GLU` with 17.8 MB/tok of intermediate global traffic.
- **Implementation (ALL flags default `0`/OFF; activated by `GGML_SYCL_Q2_0_FAST=1`)**:
  - **In-place Zero-VRAM SoA Reorder (`reorder_qw_q2_0`)**: splits `block_q2_0` (`{half d; uint8_t qs[16]}`) into contiguous 16B-aligned `[qs: nblocks*16B]` + `[d: nblocks*2B]` planes (gated by `ggml_sycl_q2_0_reorder_enabled()`, skips split buffers), with native reordered prefill support in `fused-gemm.cpp` (`fg_soa<block_q2_0>`) and `convert.cpp` / `dequantize.hpp` (`dequantize_row_q2_0_sycl_reorder`).
  - **Hybrid Zero-SLM `grf_size<128>` SIMD16 Reordered `Q2_0` MMVQ (`mmvq.cpp`)**:
    - `N == 1` (plain decode & MTP draft steps): block-per-lane `sycl::uint4` (16 blocks/iter, 2 rows/SG, zero SLM, zero shuffles) -> **186.7–200.0 GB/s** (**89.3% of B50 224 GB/s ceiling**).
    - `N == 2..8` (MTP verify `rows=5`): dword-per-lane 64B unit-stride `uint32_t` (4 blocks/iter, 4 rows/SG for `N<=5`, zero SLM, zero barriers) -> **169.7–171.7 GB/s** on FFN/LM-head.
  - **Fused `Q2_0` Gate + Up + SwiGLU/GeGLU (`fusion.cpp`, `ggml-sycl.cpp`, `mmvq.cpp`)**: single fused launch (2 gate + 2 up rows/SG) reading `q8_1_soa` activations once and applying `SiLU(gate)*up` in registers, eliminating 64 `quantize_q8_1`, 64 `MUL_MAT`, and 64 `GLU` launches per pass.
- **Build, Spills & Unit Tests**:
  - Built cleanly on **N5** (`~/bin/n5run --pull -- bash engine/build-inkling2-sycl.sh`, Intel oneAPI 2026.1.1 + SYCL AOT `bmg_g21`): **ZERO register spills** on all new `q2_0` kernels (`libggml-sycl.so.0.29.0` sha256 `dc83fe6e23a7...`).
  - Packaged as clean overlay **`autoengine-llama:5f60181-inkling2-e`** (`f37f7fed6f15`) on `autoengine-llama:5f60181-master` (all new flags default `0`/OFF).
  - Expanded standalone SYCL parity test **`engine/test-q2_0-sycl.cpp`** (`FAST=1` vs `FAST=0`): **24/24 shapes PASS** (20 `MUL_MAT` shapes `ncols=64..20480`, `N=1..8`, 3 fused `Gate+Up+SwiGLU` shapes, and 1 decode->reorder->prefill `N=32` test; **`rel_rmse <= 3e-7`**).
  - Final `OP_PROFILE` on GPU1:
    - `MUL_MAT|rows1|q2_0 5120x248320`: `2,981 -> 1,788 µs` (**`200.0 GB/s`**, 89.3% of 224 GB/s)
    - `MUL_MAT+fused2|rows1|q2_0 5120x17408`: `459.1 -> 257.7 µs` (**`194.5 GB/s`**, `1.78×` faster)
    - `MUL_MAT|rows1|q2_0 17408x5120`: `269.1 -> 131.9 µs` (**`190.1 GB/s`**, `2.04×` faster)
    - `MUL_MAT+fused2|rows5|q2_0 5120x17408`: `836.0 -> 295.5 µs` (**`169.7 GB/s`**, `2.83×` faster)
    - `MUL_MAT|rows5|q2_0 17408x5120`: `475.8 -> 226.8 µs` (**`110.5 GB/s`**, `2.10×` faster)
- **Ready-to-Run 2× B50 Script**: Prepared `/srv/noevia-models/b50-scratch/speed5/run_bonsai_2gpu.sh` (`-sm tensor -ts 50,50`, `GGML_SYCL_B50LINK=3`, `GGML_SYCL_Q2_0_FAST=1`, WITHOUT `LLAMA_MTP_DRAFT_VOCAB`, 49K + full 262K native `q8_0` KV NIAH; not executed on GPU0).

| `Ternary-Bonsai-2.5-27B Q2_0` (1× B50 GPU1, `GGML_SYCL_Q2_0_FAST=1`) | Peak GPU1 VRAM | Short TTFT | Short `tg` | Coding `tg` (`C1 / C2`) | 49K `pp` | 49K `tg` | 127K `q8_0` NIAH `pp / tg` | Exact Token Parity vs Default-OFF |
|---|---:|---:|---:|---|---:|---:|---|---|
| *Baseline: Plain, `Q2_0_FAST=0` (Default-OFF)* | *11,987 MiB* | *948.2 ms* | *6.36* | *6.27 (`6.30 / 6.24`)* | *353.35* | *5.56* | *—* | *REF* |
| *Previous: Plain, `inkling2-d`* | *11,987 MiB* | *814.8 ms* | *12.22* | *12.03 (`12.06 / 11.99`)* | *371.06* | *9.42* | *—* | *128/128 49K, 2/2 C, 2/5 S* |
| **Plain, `inkling2-e` (`5f60181-inkling2-e`)** | **12,068 MiB** | **692.6 ms** *(-15.0%)* | **20.17 *(+65.1% vs d, 3.17× vs OFF)*** | **20.09 *(+67.0%; `20.11 / 20.08`)*** | **383.99** *(+3.5%)* | **14.60 *(+55.0% vs d)*** | *—* | **128/128 49K (100%)**, **2/2 coding**, 3/5 short |
| *Previous: MTP `n-max=4`, `inkling2-d` (NO draft vocab)* | *13,610 MiB* | *865.4 ms* | *15.92* | *25.64 (`24.98 / 26.30`)* | *343.79* | *13.15* | *274.49 / 18.13 (PASS)* | *128/128 49K, 2/2 C, 4/5 S* |
| **MTP `n-max=4`, `inkling2-e` (NO `LLAMA_MTP_DRAFT_VOCAB`)** | **13,611 MiB** *(128K: 15,108 MiB)* | **728.1 ms** *(-15.9%)* | **31.86 *(+100.1% / 2.00× vs d)*** | **51.40 *(+100.5%; `50.08 / 52.72`)*** | **358.26** *(+4.2%)* | **22.40 *(+70.3% vs d; #1 1×B50!)*** | **279.73 / 28.83 *(+59.0%, PASS, 27/32)*** | **128/128 49K (100%)**, **2/2 coding (100%)**, **5/5 short (100%)** |
