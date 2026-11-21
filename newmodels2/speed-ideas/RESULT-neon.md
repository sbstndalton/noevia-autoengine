# B50 Engine Speed Results — Gemini 4 Neon (`speed-ideas-5`)

Branch: `speed-ideas-5` (pushed to `origin`). Hardware: MS02 2× Arc Pro B50, SYCL/oneAPI 2026.1.
All timed screens use uncached native prompts >= 49,152 tokens and exact token-ID parity checks.

## Fix Log (Setup Errors Resolved — Never Give Up Rule)

1. **`1200-speed5-01a..01d` (`rc=2`: `engine-token-check: unknown prompt case`)**:
   - Cause: job scripts passed `SPEED5_RUNS=1 SPEED5_CASES=49152-2`; `build_prompts(..., runs=1)` only built `49152-1`.
   - Fix (`6aadd8e8`): `speed5-run-arm.sh` auto-raises `--runs` to cover the highest case index in `SPEED5_CASES`, and `engine-token-check.py` reports requested vs available cases. Verified locally against a Python mock HTTP server before re-queuing.
2. **`1200-speed5-02-flashnext-smoke` (`rc=6`: `candidate feature was not active: llama_moe_cache: seeded`)**:
   - Cause: `ladder-speed5-flashnext.conf` omitted `-lv 4`, so `llama-server` ran at verbosity 3 and suppressed `LLAMA_LOG_INFO` from `libllama`.
   - Fix: added `-lv 4` to `evals/models/ladder-speed5-flashnext.conf`. Re-run `1200-speed5-00b-flashnext-smoke` PASSED (`rc=0`, 46s): `llama_moe_cache: seeded 4352 experts (2050 pinned, pin_frac=0.50, prefetch=1) across 15 groups (7895.51 MiB) in 3465.3 ms`, GPU0 VRAM `3549 MiB` (< 4500 cap).
3. **`1200-speed5-03-dflash2-smoke` / `04a` / `04b` (`rc=6`: `ggml-backend-meta.cpp:576: GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0) failed`)**:
   - Attempt 1 (`00c`): pinned DFlash2 to single GPU (`--spec-draft-device SYCL1 --spec-draft-ngl all --spec-draft-n-ubatch 128`). DFlash2 loaded cleanly on `SYCL1` (`1950.71 MiB` weights, `45.00 MiB` KV, `138.77 MiB` compute; `3180 MiB` free), but still aborted at `ggml-backend-meta.cpp:576` because DFlash2 shares the target model's `Meta()` `output.weight` (`SPLIT_AXIS_0` logits) and ran `ggml_top_k` on `Meta()`.
   - Attempt 2 (`4ae4b00c`, image `autoengine-llama:5f60181-speed-r5-c` built on N5, `test-hot-experts` passed, ABI-verified): in `dflash.cpp` `build_dflash2_selector()`, gather `Meta()` `res->t_logits` onto the draft's non-Meta backend (`SYCL1`) via `ggml_cont` + `ggml_backend_sched_set_tensor_backend` before `ggml_top_k` and vocab-indexed `ggml_get_rows`. Queued as `1200-speed5-01z-dflash2-smoke`.

## Experiment 1 — 27B Shared-KV Staged DPAS Flash Attention (`GGML_SYCL_FA_DPAS_SHARED_KV`)

Job `1200-speed5-01-sharedkv-screen` (`rc=0`, 586s, image `autoengine-llama:5f60181-speed-r5-a`, `ladder-speed5-sharedkv`, `49152-2`, 96 tokens, uncached, MTP d=2, q8_0 KV, `B50LINK=3`, GPU0 `8350-8352 MiB`):

| Arm | 49152-2 pp (tok/s) | 49152-2 tg (tok/s) | ms/pass | Accepted / drafted | Token Parity vs `base-vp2` | Verdict |
|---|---:|---:|---:|---:|---|---|
| `base-vp2` (`VERIFY_PLAN=2`) | 414.11 | **23.46** | **115.72** | 61/66 | Baseline (`5e3453da0d00`, matches `1100-speed4-24` bit-for-bit) | Reference |
| `skv1-tc2` (`SHARED_KV=1`) | 405.93 | 23.39 | 116.04 | 61/66 | **96/96 MATCH** (`5e3453da0d00`) | **DROP** (flat, -0.3%) |
| `skv3-splitnb` (`SHARED_KV=3`) | 401.53 | 22.38 | 117.91 | 60/68 | **96/96 MATCH** (`5e3453da0d00`) | **DROP** (-4.6%) |
| `skv4-w1` (`SHARED_KV=4`) | 397.69 | 21.46 | 116.47 | 58/72 | DIFF at token 15 (`421` vs `321`) | **DROP** (-8.5%, drift) |

**Analysis**: Qwen3.8-27B has only 16 full-attention layers (`nkvh=1` per GPU, `D=256`, `G=6`). At 49,152 `q8_0` KV tokens, total KV traffic across all 16 layers is ~429 MB (~1.9 ms/pass at 224 GB/s), and `VERIFY_PLAN=2` already shares KV reads across the 3 verifier rows. The remaining ~112 ms/pass is dense weights + GDN + PCIe exchange. Fast-drop `SHARED_KV=1..4` (left opt-in, default off) and pivot directly to high-leverage wins: Flash-Next MoE cache + sparse FA, 27B DFlash2 block drafting, and 27B INT8 XMX prefill GEMM.
